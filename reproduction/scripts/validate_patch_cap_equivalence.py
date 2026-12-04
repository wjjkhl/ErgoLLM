#!/usr/bin/env python3
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
from release_paths import checkpoint_path, checkpoint_shard

EXPECTED_CORE_SHA = "6573488979696e9c89e786dc164f9a89199453b05939c8b90e4889f7dd669634"
LEGACY_CORE_SHA = "18ff91fdb7982f49d386e5b5cf9c3ebf48321adb20bb5bc480c4ef329b29f18c"
SHAPES = {
    "self_attn.q_proj": [4096, 4096],
    "self_attn.k_proj": [1024, 4096],
    "self_attn.v_proj": [1024, 4096],
    "self_attn.o_proj": [4096, 4096],
    "mlp.gate_proj": [14336, 4096],
    "mlp.up_proj": [14336, 4096],
    "mlp.down_proj": [4096, 14336],
}

def audit_cap_equivalence(record):
    failures = []
    checks = []
    if record.get("status") in ("loading", "compressing") and len(record.get("matrices", [])) < 224:
        return {"status": "pending_complete_compression", "conditional_equivalence_proved": False,
                "completed_matrices": record.get("completed_matrices", 0),
                "failures": [], "matrix_checks": [],
                "interpretation": "Input is incomplete; no full-model equivalence conclusion is made."}
    if record.get("status") in ("failed", "cancelled", "terminated"):
        failures.append(("input_run_failed", record.get("status")))
    cfg = record["cfg"]
    expected_cfg = {
        "K": 4, "U": 16384, "B": 4096,
        "eps_list": [.15, .08, .05],
        "refine_list": [64, 64, 64], "seed": 3047,
        "target_max_abs": .004,
        "target_mean_abs": .0005, "target_rmse": .0008,
        "max_patch_ratio": .15, "scale_mode": "rowcol",
        "scale_iters": 1, "scale_eps": 1e-6,
    }
    for key, value in expected_cfg.items():
        if cfg.get(key) != value:
            failures.append(("cfg", key, cfg.get(key), value))
    if record.get("dtype") != "float16":
        failures.append(("dtype", record.get("dtype")))
    if record.get("model_path") != checkpoint_path("llama3"):
        failures.append(("model_path", record.get("model_path")))
    subchunk = cfg.get("group_subchunk")
    if type(subchunk) is not int or subchunk <= 0:
        failures.append(("invalid_group_subchunk", subchunk))
    toggles = record.get("variant_toggles")
    if toggles is not None and toggles != {"search_mode": "firsthit", "transport_kind": "gaussian", "codec_mode": "best"}:
        failures.append(("non_full_variant_toggles", toggles))
    source = record.get("source_sha256")
    if isinstance(source, dict):
        source = source.get("compression_core.py")
    if source not in (EXPECTED_CORE_SHA, LEGACY_CORE_SHA):
        failures.append(("core_sha", source))
    rows = record.get("matrices", [])
    if (len(rows) != 224 or record.get("matrix_count") != 224
            or record.get("completed_matrices") != 224):
        failures.append(("incomplete_matrix_coverage", len(rows)))
    expected_keys = {(i, name) for i in range(32) for name in SHAPES}
    actual_keys = [(int(r["layer"]), r["name"]) for r in rows]
    if len(set(actual_keys)) != len(actual_keys) or set(actual_keys) != expected_keys:
        failures.append(("duplicate_or_missing_matrix",))
    if [r["idx"] for r in rows] != list(range(224)):
        failures.append(("non_contiguous_matrix_order",))
    if record.get("compressed_linear_parameters") != 6_979_321_856:
        failures.append(("linear_parameter_denominator",))
    if record.get("summary", {}).get("n") != 6_979_321_856:
        failures.append(("decoded_parameter_coverage",))

    for r in rows:
        tag = (r["layer"], r["name"])
        shape = SHAPES.get(r["name"])
        if r.get("shape") != shape:
            failures.append((tag, "shape", r.get("shape"), shape))
            continue
        n = math.prod(shape)
        g = n // 4
        b5 = int(max(0, min(g, int(.05 * g))))
        b10 = int(max(0, min(g, int(.10 * g))))
        b15 = int(max(0, min(g, int(.15 * g))))
        p = r["patched_groups"]
        ps = r["patch_stats_encoder"]
        if r.get("groups") != g or r.get("seed") != 3047 + r["idx"]:
            failures.append((tag, "groups_or_seed"))
        if not (type(p) is int and 0 <= p <= b5 < b10 < b15):
            failures.append((tag, "not_below_smallest_budget", p, b5))
        if ps.get("patched_groups") != p or ps.get("budget_groups") != b15:
            failures.append((tag, "inconsistent_patch_accounting"))
        if ps.get("relax_steps") != 0:
            failures.append((tag, "threshold_relaxation", ps.get("relax_steps")))
        if r.get("targets_used") != {
            "tmax": .004, "tmean": .0005, "trmse": .0008
        }:
            failures.append((tag, "targets_changed", r.get("targets_used")))
        stages = r.get("stage_count", len(r.get("stage_codecs", [])))
        if stages != 3:
            failures.append((tag, "stage_count", stages))
        for name in ("remain_max_abs", "remain_mean_abs", "remain_rmse"):
            value = ps.get(name)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                failures.append((tag, "nonfinite_encoder_stat", name, value))
        for error_name in ("decoded_error", "loaded_error"):
            err = r.get(error_name, {})
            if err.get("n") != n:
                failures.append((tag, "wrong_error_denominator", error_name))
            for name in ("sse", "sae", "max_abs", "rmse", "mae"):
                value = err.get(name)
                if (not isinstance(value, (int, float))
                        or not math.isfinite(value) or value < 0):
                    failures.append((tag, "invalid_error", error_name, name, value))
        checks.append({"layer": tag[0], "name": tag[1], "patched_groups": p,
                       "budget5": b5, "budget10": b10, "budget15": b15,
                       "slack_to_cap5": b5-p})
    return {
        "status": "proved_conditional_equivalence" if not failures else "sufficient_conditions_not_met",
        "conditional_equivalence_proved": not failures,
        "not_proved_does_not_imply_different": True,
        "same_group_subchunk_required": cfg.get("group_subchunk"),
        "failures": failures,
        "matrix_checks": checks,
        "interpretation": (
            "same tensor payload and reconstruction under only-cap change; "
            "not independent cap5/cap10 measurements; task scores require "
            "separately verified completed evaluation"
        ),
    }

def safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {str(k): safe(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [safe(v) for v in value]
    return value

def reject_nonfinite(token):
    raise ValueError("Nonfinite JSON constant: " + token)

def main():
    parser=argparse.ArgumentParser(description='Read-only CPU validator for the conditional cap=5/10/15 equivalence proof.')
    parser.add_argument("input",help="Full completed LLaMA-3 K4-quality run JSON")
    parser.add_argument("--output",help="Optional new result file; existing files are refused")
    args=parser.parse_args()
    source=Path(args.input)
    raw=source.read_bytes()
    try:
        data=json.loads(raw,parse_constant=reject_nonfinite)
        result=audit_cap_equivalence(data)
    except Exception as exc:
        result={"status":"invalid_or_incompatible_input",
                "conditional_equivalence_proved":False,
                "error":{"type":type(exc).__name__,"message":str(exc)}}
    result.update(input_path=str(source.resolve()),
                  input_sha256=hashlib.sha256(raw).hexdigest(),
                  validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  reviewed_core_sha256=EXPECTED_CORE_SHA,
                  compatible_historical_core_sha256=LEGACY_CORE_SHA,
                  checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  gpu_used=False)
    result=safe(result)
    text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if args.output:
        output=Path(args.output)
        if output.exists():
            raise RuntimeError("Refusing to overwrite proof evidence: "+str(output))
        with output.open("x",encoding="utf-8") as stream:
            stream.write(text)
    print(text,flush=True)
    if result["status"]=="pending_complete_compression":
        return 3
    return 0 if result["conditional_equivalence_proved"] else 2

if __name__=="__main__":
    raise SystemExit(main())
