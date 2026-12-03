#!/usr/bin/env python3
"""Owned result writes and strict GSM8K-5shot validation. Import is CPU-only."""
from __future__ import annotations
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import time
import traceback
import uuid

TASK = "gsm8k"
N = 1319
FILTERS = ("strict-match", "flexible-extract")

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def five_shot_protocol():
    return dict(tasks=[TASK], num_fewshot=5, limit=None, seed=1234,
                random_seed=1234, numpy_random_seed=1234, torch_random_seed=1234,
                fewshot_random_seed=1234, batch_size=16, log_samples=True,
                chat_template=False, bootstrap_iters=1000)

class OwnedRun:
    """Reserve a new report exclusively; failure writes require this instance."""
    def __init__(self, root, label, outputs, runner_path):
        self.root = Path(root).resolve()
        for folder in ("results", "logs"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label):
            raise ValueError("run-label must be a simple filename stem")
        self.label = label
        self.instance_id = uuid.uuid4().hex
        self.report_path = self.root / "results" / (label + ".json")
        self.outputs = {self.report_path, *(Path(p).resolve() for p in outputs)}
        for path in self.outputs:
            if path.parent not in (self.root/"results", self.root/"logs") or not path.name.startswith(label):
                raise ValueError("Output path outside this run: " + str(path))
        self.runner_path = Path(runner_path).resolve()
        self.runner_sha256 = sha256(self.runner_path)
        self.support_sha256 = sha256(Path(__file__))
        self.owned = False

    def _metadata(self, obj):
        out = dict(obj)
        expected = dict(run_instance_id=self.instance_id, runner_sha256=self.runner_sha256,
                        run_safety_sha256=self.support_sha256)
        for key, value in expected.items():
            if key in out and out[key] != value:
                raise RuntimeError("Provenance field disagrees with owning process: " + key)
            out[key] = value
        return out

    def _temporary(self, path, obj):
        temp = path.with_name(path.name + ".tmp." + self.instance_id + "." + uuid.uuid4().hex)
        with temp.open("x", encoding="utf-8") as handle:
            json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        return temp

    def reserve(self, initial):
        if self.owned:
            raise RuntimeError("Run was already reserved")
        for path in self.outputs:
            if path.exists() or path.is_symlink():
                raise FileExistsError("Refusing an existing run output: " + str(path))
        temp = self._temporary(self.report_path, self._metadata(initial))
        try:
            os.link(temp, self.report_path)  # exclusive and atomic; never replaces old output
            self.owned = True
        finally:
            temp.unlink(missing_ok=True)

    def read_owned(self):
        if not self.owned or self.report_path.is_symlink():
            raise RuntimeError("No owned regular report")
        current = json.loads(self.report_path.read_text(encoding="utf-8"))
        if current.get("run_instance_id") != self.instance_id:
            raise RuntimeError("Report instance ID no longer belongs to this process")
        return current

    def write(self, obj):
        self.read_owned()
        temp = self._temporary(self.report_path, self._metadata(obj))
        try:
            self.read_owned()  # verify ownership again immediately before replacement
            os.replace(temp, self.report_path)
        finally:
            temp.unlink(missing_ok=True)

    def fail(self, exc):
        if not self.owned:
            return False
        try:
            current = self.read_owned()
            current.update(status="failed", error=repr(exc),
                           traceback=traceback.format_exc(), end_unix=time.time())
            self.write(current)
            return True
        except Exception:
            return False  # foreign/changed reports must remain untouched

    def staging_path(self, final):
        final = Path(final).resolve()
        if final not in self.outputs or final == self.report_path:
            raise ValueError("Evaluation path was not registered by this run")
        if final.exists() or final.is_symlink():
            raise FileExistsError("Evaluation output already exists: " + str(final))
        stage = final.with_name(final.name + ".running." + self.instance_id)
        if stage.exists() or stage.is_symlink():
            raise FileExistsError(stage)
        return stage

    def publish(self, stage, final):
        self.read_owned()
        final = Path(final).resolve()
        expected = final.with_name(final.name + ".running." + self.instance_id)
        if final not in self.outputs or Path(stage) != expected or Path(stage).is_symlink():
            raise RuntimeError("Unowned evaluation staging file")
        data = json.loads(Path(stage).read_text(encoding="utf-8"))
        if data.get("_audit_run", {}).get("instance_id") != self.instance_id:
            raise RuntimeError("Evaluation staging instance ID mismatch")
        os.link(stage, final)  # fails rather than replacing any pre-existing final JSON
        Path(stage).unlink()

def validate_gsm5_result(data, expected_model_path):
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    require(data.get("status") == "completed", "GSM8K evaluation is not completed")
    protocol = data.get("protocol", {})
    for key, expected in dict(tasks=[TASK], num_fewshot=5, limit=None, seed=1234,
                              batch_size=16, log_samples=True, chat_template=False).items():
        require(key in protocol and protocol[key] == expected, "Wrong evaluation protocol: " + key)
    model = data.get("runtime", {}).get("model", {})
    require(model.get("dtype") == "torch.float16", "5-shot audit requires actual FP16")
    require(model.get("path") == str(expected_model_path), "Model identity path mismatch")
    require(data.get("n-samples", {}).get(TASK) == {"original": N, "effective": N}, "Expected full 1319 documents")
    require(data.get("dataset_metadata", {}).get(TASK, {}).get("eval_doc_count") == N,
            "Task metadata count mismatch")
    config = data.get("configs", {}).get(TASK, {})
    require(config.get("num_fewshot") == 5, "Actual task config is not five-shot")
    raw = data.get("raw_by_task", {}).get(TASK, {})
    require(raw.get("n-shot", {}).get(TASK) == 5, "Raw harness n-shot is not five")
    require(raw.get("n-samples", {}).get(TASK) == {"original": N, "effective": N}, "Raw count mismatch")
    for key in ("random_seed", "numpy_seed", "torch_seed", "fewshot_seed"):
        require(raw.get("config", {}).get(key) == 1234, "Wrong raw harness seed: " + key)
    require(raw.get("config", {}).get("batch_size") == 16, "Raw harness batch is not 16")
    metrics = data.get("results", {}).get(TASK, {})
    for key, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            require(math.isfinite(value), "Nonfinite task metric: " + key)
    for filt in FILTERS:
        key = "exact_match," + filt
        value = metrics.get(key)
        require(isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and 0 <= value <= 1, "Missing/invalid score: " + key)
        require(raw.get("results", {}).get(TASK, {}).get(key) == value, "Raw aggregate mismatch: " + key)
    samples = raw.get("samples", {}).get(TASK)
    require(isinstance(samples, list) and len(samples) == N * len(FILTERS), "Missing full two-filter sample records")
    groups = {f: {} for f in FILTERS}
    for row in samples:
        filt, doc_id = row.get("filter"), row.get("doc_id")
        require(filt in groups and isinstance(doc_id, int) and not isinstance(doc_id, bool), "Invalid filter/document ID")
        require(doc_id not in groups[filt], "Duplicate filter/document pair")
        score = row.get("exact_match")
        require(isinstance(score, (int, float)) and not isinstance(score, bool)
                and math.isfinite(score) and score in (0, 1), "Invalid per-document exact_match")
        require(all(isinstance(row.get(k), str) and row[k] for k in ("doc_hash", "prompt_hash", "target_hash")),
                "Missing per-document provenance hashes")
        require("arguments" in row and "resps" in row and "filtered_resps" in row, "Missing raw generation evidence")
        groups[filt][doc_id] = row
    require(all(len(rows) == N for rows in groups.values()), "Filter does not cover all 1319 documents")
    require(set(groups[FILTERS[0]]) == set(groups[FILTERS[1]]), "Filter document sets differ")
    correct = {}
    for filt, rows in groups.items():
        correct[filt] = sum(int(row["exact_match"]) for row in rows.values())
        require(math.isclose(correct[filt]/N, metrics["exact_match,"+filt], rel_tol=0, abs_tol=1e-12),
                "Per-document score aggregation differs from reported score")
    for doc_id in groups[FILTERS[0]]:
        left, right = (groups[f][doc_id] for f in FILTERS)
        require(all(left[k] == right[k] for k in ("resps", "doc_hash", "prompt_hash", "target_hash")),
                "Extraction filters did not use the same document/prompt/generation")
    return dict(status="valid", n_documents=N, n_saved_filter_rows=len(samples),
                correct_by_filter=correct, per_document_aggregate_matches=True)

def run_and_publish_gsm5(owner, model, tokenizer, report, output_path):
    """Call the frozen helper; preserve all its fields and add provenance only."""
    from audit_eval import run_audit_eval, save_json
    from lm_eval.models.huggingface import HFLM
    output_path = Path(output_path).resolve()
    stage = owner.staging_path(output_path)
    protocol = five_shot_protocol()
    protocol.update(output_path=str(output_path), progress_path=str(stage))
    report["extra_protocol"] = protocol
    report["extra_evaluation"] = dict(status="running", path=str(output_path), progress_path=str(stage))
    owner.write(report)
    # In this installed HFLM this is a constant property. Failure after a library
    # change is explicit; do not silently guess a generation-length default.
    default_max_gen = HFLM.max_gen_toks.fget(None)
    if not isinstance(default_max_gen, int) or default_max_gen <= 0:
        raise RuntimeError("Unable to identify actual HFLM max_gen_toks default")
    hflm_file = Path(inspect.getfile(HFLM)).resolve()
    run_audit_eval(model, tokenizer, tasks=[TASK], output_path=str(stage),
                   batch_size=16, num_fewshot=5, limit=None, seed=1234,
                   log_samples=True)
    data = json.loads(stage.read_text(encoding="utf-8"))
    validation = validate_gsm5_result(data, report["model_path"])
    generation = data["configs"][TASK].get("generation_kwargs", {})
    protocol["generation_observation"] = dict(
        task_generation_kwargs=generation,
        hflm_default_max_gen_toks=default_max_gen,
        effective_max_gen_toks_before_transformers_overrides=generation.get("max_gen_toks", default_max_gen),
        hflm_context_max_length=data["raw_by_task"][TASK].get("max_length"),
        raw_harness_gen_kwargs=data["raw_by_task"][TASK]["config"].get("gen_kwargs"),
        hflm_source_path=str(hflm_file), hflm_source_sha256=sha256(hflm_file))
    if "extra_protocol" in data or "_audit_run" in data:
        raise RuntimeError("Frozen helper unexpectedly supplied reserved provenance keys")
    data["extra_protocol"] = protocol
    data["_audit_run"] = dict(
        instance_id=owner.instance_id, run_label=owner.label,
        runner_path=str(owner.runner_path), runner_sha256=owner.runner_sha256,
        run_safety_sha256=owner.support_sha256,
        source_sha256=report.get("source_sha256"),
        kind="additional full GSM8K five-shot evaluation; separate from zero-shot results")
    data["audit_full_sample_validation"] = validation
    save_json(stage, data)  # only this instance's new staging file; helper fields unchanged
    owner.publish(stage, output_path)
    return dict(status="completed", path=str(output_path), sha256=sha256(output_path),
                results=data["results"][TASK], n_samples=data["n-samples"][TASK],
                task_version=data["versions"][TASK], validation=validation,
                extra_protocol=protocol)
