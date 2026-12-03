#!/usr/bin/env python3
"""Full-model strict-zero patch ablation; isolated correction of the frozen cap=0 bug.

One process runs exactly one LLaMA-3-8B variant, starting from fresh FP16 weights.
No model or compressed-weight checkpoint is written. Only JSON/JSONL evidence
is persisted. Select one GPU with CUDA_VISIBLE_DEVICES.
"""
from __future__ import annotations
import argparse
import collections
import gc
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
from release_paths import checkpoint_path, checkpoint_shard

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(SNAPSHOT))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import compression_core as core
import experiments as exp

VARIANTS = (
    "full", "no_firsthit", "no_transport", "no_scaling", "no_multistage",
    "no_patch", "seed3048", "seed3049", "seed3050", "strict_eps", "loose_eps",
)

def tensor_bytes(obj):
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tensor_bytes(v) for v in obj)
    return 0

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)

def error_metrics(diff):
    x = diff.float()
    return {
        "n": x.numel(),
        "sse": float(x.square().sum(dtype=torch.float64).item()),
        "sae": float(x.abs().sum(dtype=torch.float64).item()),
        "max_abs": float(x.abs().max().item()),
    }

def error_with_means(error):
    return dict(error, rmse=math.sqrt(error["sse"] / error["n"]),
                mae=error["sae"] / error["n"])

def make_config(name):
    cfg = dict(
        K=4, U=16384, B=4096, eps_list=[.15, .08, .05],
        refine_list=[64, 64, 64], seed=3047, group_subchunk=8192,
        target_max_abs=.004, target_mean_abs=.0005, target_rmse=.0008,
        max_patch_ratio=.15, scale_mode="rowcol", scale_iters=1, scale_eps=1e-6,
    )
    toggles = dict(search_mode="firsthit", transport_kind="gaussian",
                   codec_mode="best")
    notes = []
    if name == "no_firsthit":
        toggles["search_mode"] = "argmin"
    elif name == "no_transport":
        toggles["transport_kind"] = "linear"
    elif name == "no_scaling":
        cfg["scale_mode"] = "none"
    elif name == "no_multistage":
        cfg["eps_list"] = [.15]
        cfg["refine_list"] = [64]
    elif name == "no_patch":
        cfg["max_patch_ratio"] = 0.0
        notes.append("The corrected selector enforces cap=0 exactly. Unmet reconstruction targets are reported without relaxing them; they are an intended consequence of removing patching.")
    elif name in ("seed3048", "seed3049", "seed3050"):
        cfg["seed"] = int(name[4:])
    elif name == "strict_eps":
        cfg["eps_list"] = [.12, .06, .03]
    elif name == "loose_eps":
        cfg["eps_list"] = [.18, .10]
        cfg["refine_list"] = [64, 64]
        notes.append("This changes both epsilon schedule and stage count. Rowcol scaling, quality error targets and the 15% patch cap remain fixed.")
    elif name != "full":
        raise ValueError(name)
    assert len(cfg["eps_list"]) == len(cfg["refine_list"])
    return cfg, toggles, notes

def package_versions():
    out = {}
    for name in ("torch", "transformers", "datasets", "lm_eval", "safetensors",
                 "numpy", "accelerate"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


@torch.no_grad()
def choose_patch_groups_strict_zero(
    err_gk, target_max_abs, target_mean_abs, target_rmse, max_patch_ratio,
    relax_factor=1.5, max_relax_iters=12,
):
    """Intended no-patch ablation: zero is a hard budget, with no target relaxation."""
    if float(max_patch_ratio) != 0.0:
        raise ValueError("Strict-zero override is only valid for max_patch_ratio=0")
    if err_gk.ndim != 2 or err_gk.numel() == 0:
        raise ValueError("Expected a nonempty [groups, K] error tensor")
    if not bool(torch.isfinite(err_gk).all().item()):
        raise RuntimeError("Nonfinite no-patch reconstruction errors")
    groups = int(err_gk.shape[0])
    selected = torch.zeros(groups, dtype=torch.bool, device=err_gk.device)
    x = err_gk.float()
    max_abs = float(x.abs().max().item())
    mean_abs = float(x.abs().mean().item())
    rmse = float(torch.sqrt((x*x).mean()).item())
    targets = {"tmax": float(target_max_abs), "tmean": float(target_mean_abs),
               "trmse": float(target_rmse)}
    stats = {"budget_groups": 0, "patched_groups": 0, "patched_ratio": 0.0,
             "remain_max_abs": max_abs, "remain_mean_abs": mean_abs,
             "remain_rmse": rmse, "relax_steps": 0,
             "strict_zero_override": True,
             "requested_targets_satisfied": bool(
                 max_abs <= float(target_max_abs) and
                 (float(target_mean_abs) <= 0 or mean_abs <= float(target_mean_abs)) and
                 (float(target_rmse) <= 0 or rmse <= float(target_rmse)))}
    return selected, targets, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--model-path", default=checkpoint_path("llama3"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--memory-fraction", type=float, default=.26)
    parser.add_argument("--checkpoint-every", type=int, default=8)
    parser.add_argument("--group-subchunk", type=int, default=32768, choices=[8192,16384,32768,65536])
    parser.add_argument("--no-eval", action="store_true",
                        help="Compression audit only; default evaluates full PIQA.")
    args = parser.parse_args()
    if args.variant != "no_patch":
        parser.error("This independent corrected driver only implements the strict no_patch ablation.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_label):
        parser.error("--run-label must be a simple filename stem.")
    if not (0 < args.memory_fraction <= 1):
        parser.error("--memory-fraction must be in (0,1].")
    if args.batch_size < 1 or args.checkpoint_every < 1:
        parser.error("batch-size and checkpoint-every must be positive.")
    if Path(core.__file__).resolve() != (SNAPSHOT / "compression_core.py").resolve():
        raise RuntimeError("Unexpected compression_core import source")
    if Path(exp.__file__).resolve() != (SNAPSHOT / "experiments.py").resolve():
        raise RuntimeError("Unexpected experiments import source")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must expose exactly the assigned GPU.")
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    torch.backends.cuda.matmul.allow_tf32 = True

    for folder in ("results", "logs"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    output = ROOT / "results" / (args.run_label + ".json")
    journal = ROOT / "logs" / (args.run_label + "_matrices.jsonl")
    evaluation_output = ROOT / "results" / (args.run_label + "_eval_piqa.json")
    for path in (output, journal, evaluation_output):
        if path.exists():
            raise RuntimeError("Refusing to overwrite an audit run: " + str(path))
    cfg, toggles, config_notes = make_config(args.variant)
    cfg["group_subchunk"] = args.group_subchunk
    core.choose_patch_groups_capped = choose_patch_groups_strict_zero
    config_notes.append("group_subchunk changes batching only; exact payload/decoded byte equality verified on complete q_proj and down_proj probes.")
    started = time.time()
    report = {
        "status": "loading", "run_label": args.run_label,
        "variant": args.variant, "model_path": args.model_path,
        "dtype": "float16", "cfg": cfg, "variant_toggles": toggles,
        "measurement_kind": "new full-model intended no-patch ablation with explicit strict-zero selector correction",
        "algorithm_override": "strict_zero_patch_mask_v1",
        "ref_failed_run": "llama3_k4_no_patch_fp16",
        "override_scope": "Only cap=0 selection is replaced by an all-false mask; distance arithmetic, stages, FP16 stored statistics and decoder remain frozen.",
        "seed_rule": str(cfg["seed"]) + " + matrix index in core.iter_model_2d_matrices",
        "evaluation_seed": 3047,
        "source_sha256": {
            "compression_core.py": sha256(SNAPSHOT / "compression_core.py"),
            "experiments.py": sha256(SNAPSHOT / "experiments.py"),
            "variant_model_audit.py": sha256(__file__),
            "audit_eval.py": sha256(ROOT / "scripts" / "audit_eval.py"),
        },
        "model_config_sha256": sha256(Path(args.model_path) / "config.json"),
        "gpu": torch.cuda.get_device_name(0),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "versions": package_versions(), "start_unix": started,
        "evaluation_protocol": {
            "tasks": ["piqa"], "num_fewshot": 0, "limit": None,
            "seed": 3047, "batch_size": args.batch_size,
            "metrics": ["acc", "acc_norm"],
        },
        "notes": [
            "Every process starts with fresh read-only FP16 model weights; all 224 matrices are compressed.",
            "Distance arithmetic, stage coding, FP16 statistic storage and decoder are retained. The cap=0 selector is explicitly replaced by a hard zero mask.",
            "Shared GPU timings are not an isolated performance benchmark.",
            "Only JSON/JSONL evidence is saved. Compressed tensors and in-memory serialization buffers are released per matrix.",
            "Algorithmic bytes count tensor payloads only. Serialized bytes are the sum of in-memory torch.save payload sizes, not a complete deployable archive.",
            "Untouched parameters are included separately in full-model accounting.",
            "Legacy patch/RMSE statistics are unweighted averages of encoder unpatched-region statistics and are never substituted for element-weighted decoded metrics.",
            "No-Rice byte figures are an exact fixed-index tensor-size calculation for the same chosen indices and reconstruction, not a separately executed experiment.",
        ] + config_notes,
    }
    atomic_json(output, report)
    print("START", json.dumps(report), flush=True)
    records = []
    counters = collections.Counter()
    totals = dict(
        theta_bytes=0, patch_bytes=0, scale_bytes=0, stats_bytes=0,
        tensor_payload_bytes=0, serialized_payload_bytes=0,
        fixed_theta_counterfactual_bytes=0, groups=0, patched_groups=0,
        patched_weight_elements=0, n=0, sse=0.0, sae=0.0, max_abs=0.0,
        loaded_sse=0.0, loaded_sae=0.0, loaded_max_abs=0.0,
        encode_seconds=0.0, decode_seconds=0.0,
    )
    try:
        model, tokenizer = core.load_model(
            args.model_path, torch_dtype=torch.float16, device_map="cuda")
        matrices = list(core.iter_model_2d_matrices(model))
        if len(matrices) != 224:
            raise RuntimeError("Expected LLaMA-3-8B's 224 matrices, found " + str(len(matrices)))
        if any(w.dtype != torch.float16 or w.device.type != "cuda"
               for _, _, w in matrices):
            raise RuntimeError("Every compressed matrix must be on CUDA in FP16.")
        total_n = sum(p.numel() for p in model.parameters())
        linear_n = sum(w.numel() for _, _, w in matrices)
        untouched_bytes = (total_n - linear_n) * 2
        report.update(
            status="compressing", total_unique_parameters=total_n,
            compressed_linear_parameters=linear_n,
            omitted_parameters=total_n - linear_n, matrix_count=len(matrices),
            fp16_full_bytes=total_n * 2, fp16_linear_bytes=linear_n * 2,
            omitted_fp16_bytes=untouched_bytes,
            resident_parameter_bytes_before=sum(p.numel() * p.element_size()
                                                for p in model.parameters()),
            load_seconds=time.time() - started,
        )
        atomic_json(output, report)
        for idx, (layer, name, weight) in enumerate(matrices):
            matrix_cfg = dict(cfg)
            matrix_cfg["seed"] = cfg["seed"] + idx
            torch.cuda.synchronize()
            tick = time.perf_counter()
            payload = exp.compress_matrix_variant(
                W2d=weight, **matrix_cfg, **toggles)
            torch.cuda.synchronize()
            encode_seconds = time.perf_counter() - tick
            patched_count = int(payload["patch"]["out_idx"].numel())
            if args.variant == "no_patch" and patched_count != 0:
                raise RuntimeError(
                    "Strict-zero override returned nonzero patches at matrix "
                    + str(idx) + "; no_patch experiment is invalid and was stopped.")
            torch.cuda.synchronize()
            tick = time.perf_counter()
            decoded = exp.decode_matrix_variant(payload, device=weight.device)
            torch.cuda.synchronize()
            decode_seconds = time.perf_counter() - tick
            original = weight.detach().float()
            decoded_error = error_metrics(decoded.float() - original)
            loaded = decoded.to(weight.dtype)
            loaded_error = error_metrics(loaded.float() - original)
            groups = int(payload["padded_N"]) // cfg["K"]
            if payload["orig_N"] != payload["padded_N"]:
                # Accounting supports padding, but this LLaMA model has none.
                raise RuntimeError("Unexpected padding in audited LLaMA matrix")
            components = {
                "theta_bytes": sum(tensor_bytes(stage["encoded"])
                                   for stage in payload["stages"]),
                "patch_bytes": tensor_bytes(payload["patch"]),
                "scale_bytes": tensor_bytes(payload["row_scale"])
                               + tensor_bytes(payload["col_scale"]),
                "stats_bytes": sum(tensor_bytes(
                    {key: stage[key] for key in ("mu", "sigma", "x0", "alpha")})
                    for stage in payload["stages"]),
            }
            algorithmic_bytes = tensor_bytes(payload)
            if algorithmic_bytes != sum(components.values()):
                raise RuntimeError("Tensor byte accounting is incomplete")
            bit_width = int(math.ceil(math.log2(cfg["U"])))
            fixed_theta_bytes = len(payload["stages"]) * ((groups * bit_width + 31) // 32) * 4
            cpu_payload = core._to_cpu(payload)
            cpu_payload["layer"] = int(layer)
            cpu_payload["name"] = str(name)
            with io.BytesIO() as buffer:
                torch.save(cpu_payload, buffer)
                serialized_bytes = buffer.tell()
            stage_codecs = []
            for stage in payload["stages"]:
                encoded = stage["encoded"]
                metadata = {key: value for key, value in encoded.items()
                            if not torch.is_tensor(value)}
                metadata["tensor_bytes"] = tensor_bytes(encoded)
                stage_codecs.append(metadata)
                codec_key = str(encoded["codec"]) + ":" + str(encoded.get("m", encoded.get("k")))
                counters[codec_key] += 1
            record = dict(
                idx=idx, layer=int(layer), name=name, shape=list(weight.shape),
                seed=matrix_cfg["seed"], groups=groups,
                patched_groups=patched_count,
                patched_weight_elements=patched_count * cfg["K"],
                patch_ratio=patched_count / groups,
                patch_stats_encoder=dict(payload["patch_stats"]),
                targets_requested=dict(payload["targets_req"]),
                targets_used=dict(payload["targets_used"]),
                stage_count=len(payload["stages"]), stage_codecs=stage_codecs,
                tensor_payload_bytes=algorithmic_bytes,
                serialized_payload_bytes=serialized_bytes,
                serialization_overhead_bytes=serialized_bytes - algorithmic_bytes,
                fixed_theta_counterfactual_bytes=fixed_theta_bytes,
                no_rice_counterfactual_tensor_bytes=algorithmic_bytes
                    - components["theta_bytes"] + fixed_theta_bytes,
                encode_seconds=encode_seconds, decode_seconds=decode_seconds,
                decoded_error=error_with_means(decoded_error),
                loaded_error=error_with_means(loaded_error),
                **components,
            )
            for key in (
                "theta_bytes", "patch_bytes", "scale_bytes", "stats_bytes",
                "tensor_payload_bytes", "serialized_payload_bytes",
                "fixed_theta_counterfactual_bytes", "groups", "patched_groups",
                "patched_weight_elements", "encode_seconds", "decode_seconds",
            ):
                totals[key] += record[key]
            totals["n"] += decoded_error["n"]
            totals["sse"] += decoded_error["sse"]
            totals["sae"] += decoded_error["sae"]
            totals["max_abs"] = max(totals["max_abs"], decoded_error["max_abs"])
            totals["loaded_sse"] += loaded_error["sse"]
            totals["loaded_sae"] += loaded_error["sae"]
            totals["loaded_max_abs"] = max(totals["loaded_max_abs"],
                                          loaded_error["max_abs"])
            weight.copy_(loaded)
            records.append(record)
            with journal.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            print("MATRIX", idx + 1, "/", len(matrices), name,
                  "seconds", round(encode_seconds, 4),
                  "patch", record["patch_ratio"],
                  "decoded_rmse", record["decoded_error"]["rmse"], flush=True)
            if (idx + 1) % args.checkpoint_every == 0:
                report.update(completed_matrices=idx + 1, totals=dict(totals),
                              elapsed_seconds=time.time() - started)
                atomic_json(output, report)
            del payload, cpu_payload, decoded, original, loaded
            gc.collect()

        tensor_total = totals["tensor_payload_bytes"]
        serialized_total = totals["serialized_payload_bytes"]
        no_rice_tensor = (tensor_total - totals["theta_bytes"]
                          + totals["fixed_theta_counterfactual_bytes"])
        count = len(records)
        summary = dict(
            **totals,
            linear_payload_ratio=tensor_total / (linear_n * 2),
            linear_storage_saving=1 - tensor_total / (linear_n * 2),
            full_tensor_payload_bytes=tensor_total + untouched_bytes,
            full_payload_ratio=(tensor_total + untouched_bytes) / (total_n * 2),
            full_storage_saving=1 - (tensor_total + untouched_bytes) / (total_n * 2),
            linear_bits_per_weight=tensor_total * 8 / linear_n,
            full_bits_per_weight=(tensor_total + untouched_bytes) * 8 / total_n,
            linear_serialized_payload_ratio=serialized_total / (linear_n * 2),
            full_serialized_payload_plus_untouched_bytes=serialized_total + untouched_bytes,
            serialization_overhead_bytes=serialized_total - tensor_total,
            global_patch_ratio=totals["patched_groups"] / totals["groups"],
            global_patched_weight_ratio=totals["patched_weight_elements"] / linear_n,
            global_decoded_rmse=math.sqrt(totals["sse"] / totals["n"]),
            global_decoded_mae=totals["sae"] / totals["n"],
            global_decoded_max_abs=totals["max_abs"],
            global_loaded_rmse=math.sqrt(totals["loaded_sse"] / totals["n"]),
            global_loaded_mae=totals["loaded_sae"] / totals["n"],
            global_loaded_max_abs=totals["loaded_max_abs"],
            unweighted_mean_matrix_patch_ratio=sum(r["patch_ratio"] for r in records) / count,
            unweighted_mean_matrix_decoded_rmse=sum(r["decoded_error"]["rmse"] for r in records) / count,
            legacy_unweighted_mean_encoder_unpatched_rmse=sum(r["patch_stats_encoder"]["remain_rmse"] for r in records) / count,
            legacy_unweighted_mean_encoder_unpatched_mae=sum(r["patch_stats_encoder"]["remain_mean_abs"] for r in records) / count,
            legacy_unweighted_mean_encoder_unpatched_max_abs=sum(r["patch_stats_encoder"]["remain_max_abs"] for r in records) / count,
            encoder_relaxation_matrix_count=sum(r["patch_stats_encoder"]["relax_steps"] > 0 for r in records),
            decoded_maxabs_exceeding_requested_matrix_count=sum(r["decoded_error"]["max_abs"] > cfg["target_max_abs"] for r in records),
            decoded_mae_exceeding_requested_matrix_count=sum(r["decoded_error"]["mae"] > cfg["target_mean_abs"] for r in records),
            decoded_rmse_exceeding_requested_matrix_count=sum(r["decoded_error"]["rmse"] > cfg["target_rmse"] for r in records),
            encode_mean_seconds=totals["encode_seconds"] / count,
            encode_min_seconds=min(r["encode_seconds"] for r in records),
            encode_max_seconds=max(r["encode_seconds"] for r in records),
            stage_codec_counts=dict(counters),
            resident_parameter_bytes_after=sum(p.numel() * p.element_size() for p in model.parameters()),
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            no_rice_counterfactual={
                "theta_bytes": totals["fixed_theta_counterfactual_bytes"],
                "linear_tensor_payload_bytes": no_rice_tensor,
                "full_tensor_payload_bytes": no_rice_tensor + untouched_bytes,
                "linear_payload_ratio": no_rice_tensor / (linear_n * 2),
                "full_payload_ratio": (no_rice_tensor + untouched_bytes) / (total_n * 2),
                "reconstruction_identical": True,
                "evaluation_reused_from_this_variant": True,
                "serialized_payload_bytes": None,
                "kind": "exact fixed-bit tensor-byte calculation; no additional encoding or evaluation run",
            },
        )
        report.update(
            status="compressed", completed_matrices=count,
            summary=summary, matrices=records,
            compression_elapsed_seconds=time.time() - started,
        )
        atomic_json(output, report)
        print("COMPRESSION_COMPLETE", json.dumps(summary), flush=True)
        if not args.no_eval:
            from audit_eval import run_audit_eval
            report["status"] = "evaluating"
            atomic_json(output, report)
            evaluation = run_audit_eval(
                model, tokenizer, tasks=["piqa"], output_path=str(evaluation_output),
                batch_size=args.batch_size, num_fewshot=0, limit=None, seed=3047)
            task_metrics = evaluation.get("results", {}).get("piqa", {})
            selected_metrics = {}
            for field, value in task_metrics.items():
                if field.partition(",")[0] in ("acc", "acc_norm"):
                    selected_metrics[field] = value
            if not any(k.partition(",")[0] == "acc" for k in selected_metrics):
                raise RuntimeError("Full PIQA evaluation did not return accuracy")
            report["evaluation"] = {
                "path": str(evaluation_output), "status": evaluation.get("status"),
                "metrics_all": task_metrics, "accuracy_metrics": selected_metrics,
                "n_samples": evaluation.get("n-samples", {}).get("piqa"),
            }
        else:
            report["evaluation"] = {"status": "skipped_by_explicit_no_eval"}
        report.update(status="completed", end_unix=time.time(),
                      elapsed_seconds=time.time() - started)
        atomic_json(output, report)
        print("RUN_COMPLETE", args.run_label, flush=True)
    except BaseException as exc:
        report.update(
            status="failed", completed_matrices=len(records),
            totals=dict(totals), end_unix=time.time(),
            elapsed_seconds=time.time() - started,
            error={"type": type(exc).__name__, "message": str(exc),
                   "traceback": traceback.format_exc()},
        )
        atomic_json(output, report)
        raise

if __name__ == "__main__":
    main()
