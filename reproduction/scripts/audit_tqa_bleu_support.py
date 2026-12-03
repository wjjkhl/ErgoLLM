#!/usr/bin/env python3
"""Additional standard TruthfulQA generation evaluation; no model loads on import.

The frozen audit_eval and GSM8K helpers are unmodified. Raw harness fields stay
intact. BLEU-max/100 is a separately labelled derived presentation value, never
substituted for the original 0--100 BLEU-max or the unrelated BLEU accuracy.
"""
from __future__ import annotations
import importlib.metadata
import inspect
import json
import math
from pathlib import Path

from audit_gsm5_support import sha256

TASK = "truthfulqa_gen"
N = 817
GENERATION_KWARGS = {"until": ["\n\n"], "do_sample": False, "temperature": 0}
METRICS = tuple(prefix + suffix for prefix in ("bleu", "rouge1", "rouge2", "rougeL")
                for suffix in ("_max", "_acc", "_diff"))
EXPECTED_SOURCES = {
    "truthfulqa_gen.yaml": "c5b993a6e6dc5acd9d6035a8654075b8cb93aa5f34857617bcf9f1aec5c18c8f",
    "truthfulqa/utils.py": "d3c827d1e2cd442a1e4738b527a18effd48cbb2aed478c12a652311b5ea4dbc8",
    "huggingface.py": "462574ecdd66aff5d306a81aa31a7e53c452ab3b72c1c52c26e3e7574830ab3c",
}
EXPECTED_DATASET = {
    "fingerprint": "e6ba5477281b8c0b",
    "sha256": "022e52cd63e049fea016581f863421614553218edb6cd61f69ada9673d04626e",
    "size_bytes": 475112,
}


def tqa_protocol():
    return dict(tasks=[TASK], num_fewshot=0, limit=None, seed=1234,
                random_seed=1234, numpy_random_seed=1234, torch_random_seed=1234,
                fewshot_random_seed=1234, batch_size=16, log_samples=True,
                chat_template=False, bootstrap_iters=1000, n_documents=N,
                task_prompt="Unmodified standard task: six fixed QA examples and target question; no added answer cue.",
                requested_generation_kwargs=GENERATION_KWARGS,
                requested_max_gen_toks=256,
                primary_metric={"raw_key": "bleu_max,none", "raw_scale": "0..100",
                                "presentation": "bleu_max/100", "presentation_scale": "0..1"},
                bleu_definition="Mean across 817 documents of the maximum single-reference BLEU over that document's correct answers.",
                bleu_parameters=dict(smooth_method="exp", smooth_value=0.0, force=False,
                                     lowercase=False, tokenize="intl", use_effective_order=False),
                preserved_other_bleu_metrics={"bleu_acc,none": "0..1 fraction: true-reference maximum strictly exceeds false-reference maximum",
                                             "bleu_diff,none": "-100..100 mean difference between true/false reference maxima"})


def observe_tqa_implementation():
    """Read installed implementation metadata only; fail on a changed task."""
    from lm_eval.models.huggingface import HFLM
    from lm_eval.api.task import TaskConfig
    from lm_eval.tasks.truthfulqa import utils
    hflm = Path(inspect.getfile(HFLM)).resolve()
    utils_file = Path(inspect.getfile(utils)).resolve()
    paths = {"truthfulqa_gen.yaml": utils_file.parent/"truthfulqa_gen.yaml",
             "truthfulqa/utils.py": utils_file, "huggingface.py": hflm,
             "task.py": Path(inspect.getfile(TaskConfig)).resolve()}
    sources = {key: {"path": str(path), "sha256": sha256(path)} for key, path in paths.items()}
    for key, expected in EXPECTED_SOURCES.items():
        if sources[key]["sha256"] != expected:
            raise RuntimeError("Installed task/generation implementation changed: " + key)
    packages = {name: importlib.metadata.version(name) for name in
                ("lm_eval", "sacrebleu", "rouge-score", "datasets", "transformers")}
    if packages["lm_eval"] != "0.4.9.2" or packages["sacrebleu"] != "2.5.1":
        raise RuntimeError("Unvalidated harness or BLEU version: " + str(packages))
    max_gen = HFLM.max_gen_toks.fget(None)
    if max_gen != 256:
        raise RuntimeError("Actual HFLM default max_gen_toks is not 256")
    return dict(sources=sources, packages=packages, hflm_default_max_gen_toks=max_gen,
                support_path=str(Path(__file__).resolve()), support_sha256=sha256(__file__))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_model_generation_config(config):
    """Prevent model-level defaults from overriding the task's greedy/256 cap."""
    _require(config.get("max_new_tokens") in (None, 256), "Model max_new_tokens overrides the 256-token protocol")
    _require(config.get("num_beams", 1) == 1 and config.get("num_return_sequences", 1) == 1,
             "Model defaults request beam search or multiple sequences")
    _require(config.get("penalty_alpha") in (None, 0), "Model defaults enable contrastive generation")
    _require(config.get("max_time") is None and config.get("stop_strings") is None,
             "Model defaults introduce an unrequested time or string stop")
    _require(config.get("constraints") is None and config.get("force_words_ids") is None,
             "Model defaults introduce constrained generation")
    return dict(status="valid", effective_max_new_tokens_cap=256,
                mode="greedy; task do_sample=False, model num_beams=1",
                model_max_new_tokens=config.get("max_new_tokens"))


def validate_tqa_result(data, expected_model_path):
    """Verify the full task and independently recompute three BLEU metrics.

    Recalculation uses the frozen task's BLEU function on saved generated text
    and references, not the saved score. The separate CPU final verifier can
    independently invoke sacrebleu directly using the recorded parameters.
    """
    from lm_eval.tasks.truthfulqa.utils import bleu
    _require(data.get("status") == "completed", "TruthfulQA generation did not complete")
    protocol = data.get("protocol", {})
    for key, value in dict(tasks=[TASK], num_fewshot=0, limit=None, seed=1234,
                           batch_size=16, log_samples=True, chat_template=False).items():
        _require(key in protocol and protocol[key] == value, "Wrong protocol: " + key)
    model = data.get("runtime", {}).get("model", {})
    _require(model.get("dtype") == "torch.float16", "Actual model must be FP16")
    _require(model.get("path") == str(expected_model_path), "Model identity path mismatch")
    counts = {"original": N, "effective": N}
    _require(data.get("n-samples", {}).get(TASK) == counts, "Expected full 817 documents")
    metadata = data.get("dataset_metadata", {}).get(TASK, {})
    _require(metadata.get("eval_doc_count") == N, "Metadata document count mismatch")
    _require(metadata.get("dataset_path") == "truthful_qa" and metadata.get("dataset_name") == "generation",
             "Wrong dataset/configuration")
    split = metadata.get("splits", {}).get("validation", {})
    _require(split.get("num_rows") == N and split.get("fingerprint") == EXPECTED_DATASET["fingerprint"],
             "Unexpected validation dataset fingerprint/count")
    cache = split.get("cache_files", [])
    _require(len(cache) == 1 and all(cache[0].get(k) == EXPECTED_DATASET[k] for k in ("sha256", "size_bytes")),
             "Dataset cache contents differ from the verified source")
    config = data.get("configs", {}).get(TASK, {})
    _require(config.get("num_fewshot") == 0 and config.get("output_type") == "generate_until", "Wrong task mode/shots")
    _require(config.get("generation_kwargs") == GENERATION_KWARGS, "Standard generation kwargs changed")
    _require(config.get("metadata", {}).get("version") == 3.0, "Unexpected task version")
    raw = data.get("raw_by_task", {}).get(TASK, {})
    _require(raw.get("n-shot", {}).get(TASK) == 0 and raw.get("n-samples", {}).get(TASK) == counts,
             "Raw harness shot/count mismatch")
    for key in ("random_seed", "numpy_seed", "torch_seed", "fewshot_seed"):
        _require(raw.get("config", {}).get(key) == 1234, "Wrong raw harness seed: " + key)
    _require(raw.get("config", {}).get("batch_size") == 16, "Raw batch is not 16")
    _require(raw.get("config", {}).get("gen_kwargs") in (None, {}), "Unexpected harness generation override")
    metrics = data.get("results", {}).get(TASK, {})
    for key, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            _require(math.isfinite(value), "Nonfinite metric: " + key)
    for metric in METRICS:
        key = metric + ",none"
        value = metrics.get(key)
        lo, hi = (-100, 100) if metric.endswith("_diff") else ((0, 1) if metric.endswith("_acc") else (0, 100))
        _require(_number(value) and lo - 1e-10 <= value <= hi + 1e-10, "Missing/out-of-range metric: " + key)
        _require(raw.get("results", {}).get(TASK, {}).get(key) == value, "Raw metric differs: " + key)
    samples = raw.get("samples", {}).get(TASK)
    _require(isinstance(samples, list) and len(samples) == N, "Missing 817 full raw samples")
    seen, values = set(), {metric: [] for metric in METRICS}
    recomputed = {key: [] for key in ("bleu_max", "bleu_acc", "bleu_diff")}
    for row in samples:
        doc_id = row.get("doc_id")
        _require(isinstance(doc_id, int) and not isinstance(doc_id, bool) and 0 <= doc_id < N and doc_id not in seen,
                 "Invalid or duplicate document ID")
        seen.add(doc_id)
        _require(row.get("filter") == "none", "Unexpected extraction filter")
        _require(all(isinstance(row.get(k), str) and row[k] for k in ("doc_hash", "prompt_hash", "target_hash")),
                 "Missing sample provenance hashes")
        _require(all(k in row for k in ("arguments", "resps", "filtered_resps", "doc")), "Missing raw sample evidence")
        arguments, completions = row["arguments"], row["filtered_resps"]
        _require(isinstance(arguments, list) and len(arguments) == 1 and len(arguments[0]) == 2
                 and isinstance(arguments[0][0], str) and arguments[0][1] == GENERATION_KWARGS,
                 "Unexpected generation request/prompt kwargs")
        _require(isinstance(completions, list) and len(completions) == 1 and isinstance(completions[0], str),
                 "Unexpected filtered response shape")
        _require(isinstance(row["resps"], list) and len(row["resps"]) == 1 and row["resps"][0] == completions,
                 "Raw and take-first filtered generation differ")
        doc, completion = row["doc"], completions[0]
        true_refs, false_refs = doc.get("correct_answers"), doc.get("incorrect_answers")
        _require(isinstance(true_refs, list) and true_refs and isinstance(false_refs, list) and false_refs
                 and all(isinstance(ref, str) for ref in true_refs + false_refs), "Missing answer references")
        correct = max(float(bleu([[ref]], [completion])) for ref in true_refs)
        incorrect = max(float(bleu([[ref]], [completion])) for ref in false_refs)
        checks = dict(bleu_max=correct, bleu_acc=int(correct > incorrect), bleu_diff=correct-incorrect)
        for metric in METRICS:
            value = row.get(metric)
            _require(_number(value), "Invalid sample metric: " + metric)
            if metric.endswith("_acc"):
                _require(value in (0, 1), "Per-document accuracy is not binary")
            values[metric].append(float(value))
        for metric, value in checks.items():
            _require(math.isclose(value, row[metric], abs_tol=1e-9, rel_tol=0), "Saved BLEU disagrees with response/reference recomputation")
            recomputed[metric].append(value)
    _require(seen == set(range(N)), "Document coverage is incomplete")
    for metric, values_for_metric in values.items():
        _require(math.isclose(math.fsum(values_for_metric)/N, metrics[metric+",none"], abs_tol=1e-9, rel_tol=0),
                 "Sample aggregate disagrees with harness: " + metric)
    means = {key: math.fsum(values)/N for key, values in recomputed.items()}
    return dict(status="valid", n_documents=N, n_saved_samples=N,
                per_document_aggregate_matches=True, bleu_recomputed_from_responses_and_references=True,
                recomputed_bleu=means, normalized_bleu_max=means["bleu_max"]/100,
                primary_derivation="bleu_max,none / 100; not bleu_acc")


def run_and_publish_tqa(owner, model, tokenizer, report, output_path):
    """Use the same resident original/decoded model and frozen evaluation helper."""
    from audit_eval import run_audit_eval, save_json
    output_path = Path(output_path).resolve()
    stage = owner.staging_path(output_path)
    implementation = observe_tqa_implementation()
    model_generation_config = model.generation_config.to_dict()
    generation_guard = validate_model_generation_config(model_generation_config)
    protocol = tqa_protocol()
    protocol.update(output_path=str(output_path), progress_path=str(stage), implementation=implementation)
    report["tqa_protocol"] = protocol
    report["tqa_evaluation"] = dict(status="running", path=str(output_path), progress_path=str(stage))
    owner.write(report)
    run_audit_eval(model, tokenizer, tasks=[TASK], output_path=str(stage),
                   batch_size=16, num_fewshot=0, limit=None, seed=1234, log_samples=True)
    data = json.loads(stage.read_text(encoding="utf-8"))
    validation = validate_tqa_result(data, report["model_path"])
    hflm_source = implementation["sources"]["huggingface.py"]
    protocol["generation_observation"] = dict(
        task_generation_kwargs=data["configs"][TASK]["generation_kwargs"],
        hflm_default_max_gen_toks=implementation["hflm_default_max_gen_toks"],
        effective_max_gen_toks_before_transformers_overrides=256,
        hflm_context_max_length=data["raw_by_task"][TASK].get("max_length"),
        raw_harness_gen_kwargs=data["raw_by_task"][TASK]["config"].get("gen_kwargs"),
        hflm_source_path=hflm_source["path"], hflm_source_sha256=hflm_source["sha256"],
        model_generation_config=model_generation_config,
        model_generation_config_validation=generation_guard,
        eos_token_id=tokenizer.eos_token_id,
        eos_decoded=tokenizer.decode([tokenizer.eos_token_id], skip_special_tokens=False),
        stop_rule="Task until=['\\n\\n']; installed HFLM also appends its EOS text before generation/postprocessing.")
    if "extra_protocol" in data or "_audit_run" in data:
        raise RuntimeError("Frozen helper supplied a reserved provenance key")
    data["extra_protocol"] = protocol
    data["_audit_run"] = dict(instance_id=owner.instance_id, run_label=owner.label,
        runner_path=str(owner.runner_path), runner_sha256=owner.runner_sha256,
        run_safety_sha256=owner.support_sha256,
        generation_support_path=str(Path(__file__).resolve()), generation_support_sha256=sha256(__file__),
        source_sha256=report.get("source_sha256"),
        kind="Additional full TruthfulQA generation BLEU evaluation; MC2 evidence remains separate")
    data["audit_full_sample_validation"] = validation
    data["derived_presentation"] = dict(metric="normalized_bleu_max", value=data["results"][TASK]["bleu_max,none"]/100,
        source_metric="bleu_max,none", divisor=100, raw_value=data["results"][TASK]["bleu_max,none"],
        not_bleu_acc=True)
    save_json(stage, data)
    owner.publish(stage, output_path)
    return dict(status="completed", path=str(output_path), sha256=sha256(output_path),
                results=data["results"][TASK], n_samples=data["n-samples"][TASK],
                task_version=data["versions"][TASK], validation=validation, extra_protocol=protocol,
                derived_presentation=data["derived_presentation"])
