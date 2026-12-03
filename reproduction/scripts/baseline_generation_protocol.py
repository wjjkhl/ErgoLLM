#!/usr/bin/env python3
"""Fresh FP16 base model; standard full TQA BLEU and/or GSM8K five-shot."""
from __future__ import annotations
import argparse
import importlib.metadata
import os
from pathlib import Path
import sys
import time
from release_paths import checkpoint_path, checkpoint_shard

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
sys.path.insert(0, str(ROOT.parent))
for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[key] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from audit_gsm5_support import OwnedRun, five_shot_protocol, run_and_publish_gsm5, sha256
from audit_tqa_bleu_support import tqa_protocol, observe_tqa_implementation, run_and_publish_tqa
import torch
import compression_core as core

MODEL_PATHS = {
    "llama2": checkpoint_path("llama2"),
    "llama3": checkpoint_path("llama3"),
    "opt": checkpoint_path("opt"),
}
RUN = None


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-label", choices=MODEL_PATHS, required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--gsm8k-five-shot", action="store_true")
    parser.add_argument("--truthfulqa-bleu", action="store_true")
    parser.add_argument("--batch-size", type=int, choices=[16], default=16)
    parser.add_argument("--memory-gib", type=float, default=30.0)
    parser.add_argument("--memory-fraction", type=float, default=.26)
    args = parser.parse_args()
    if not args.gsm8k_five_shot and not args.truthfulqa_bleu:
        parser.error("Select --truthfulqa-bleu and/or --gsm8k-five-shot")
    if not (0 < args.memory_fraction <= 1) or args.memory_gib <= 0:
        parser.error("Use positive memory-gib and memory-fraction in (0,1].")
    if Path(core.__file__).resolve() != (ROOT.parent/"compression_core.py").resolve():
        raise RuntimeError("Unexpected frozen compression_core import")
    model_path = MODEL_PATHS[args.model_label]
    gsm_path = ROOT/"results"/(args.run_label+"_eval_gsm8k_5shot.json")
    tqa_path = ROOT/"results"/(args.run_label+"_eval_truthfulqa_gen.json")
    outputs = ([tqa_path] if args.truthfulqa_bleu else []) + ([gsm_path] if args.gsm8k_five_shot else [])
    RUN = OwnedRun(ROOT, args.run_label, outputs, __file__)
    started = time.time()
    report = dict(
        status="initializing", run_label=args.run_label, model_path=model_path,
        dtype="float16", measurement_kind="New original-model full standard generation evaluations",
        cli=sys.argv, start_unix=started,
        extra_protocol=five_shot_protocol() if args.gsm8k_five_shot else None,
        tqa_protocol=tqa_protocol() if args.truthfulqa_bleu else None,
        source_sha256={"compression_core.py": sha256(ROOT.parent/"compression_core.py"),
                       "audit_eval.py": sha256(ROOT/"scripts/audit_eval.py"),
                       "audit_gsm5_support.py": sha256(ROOT/"scripts/audit_gsm5_support.py"),
                       "audit_tqa_bleu_support.py": sha256(ROOT/"scripts/audit_tqa_bleu_support.py")},
        notes=["Fresh FP16 base weights loaded with frozen core.load_model.",
               "Optional full817 TQA generation precedes optional full1319 GSM8K five-shot; same resident model.",
               "Generation protocol: seed1234, batch16, log_samples=True, standard task prompt/stops, HFLM maxgen256.",
               "No model or compressed-weight checkpoint is saved.",
               "Shared GPU timings are not isolated performance benchmarks."])
    RUN.reserve(report)
    if args.truthfulqa_bleu:
        observe_tqa_implementation()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one assigned GPU with CUDA_VISIBLE_DEVICES")
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    torch.manual_seed(1234)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    total_memory = torch.cuda.get_device_properties(0).total_memory
    fraction = min(args.memory_fraction, args.memory_gib*1024**3/total_memory)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    report.update(status="loading", CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"),
        gpu=torch.cuda.get_device_name(0), gpu_total_memory_bytes=total_memory,
        allocator_memory_cap=dict(requested_gib=args.memory_gib, requested_fraction=args.memory_fraction,
            effective_fraction=fraction, effective_limit_bytes=int(total_memory*fraction)),
        model_config_sha256=sha256(Path(model_path)/"config.json"),
        versions={n: importlib.metadata.version(n) for n in
                  ("torch", "transformers", "datasets", "lm_eval", "safetensors")})
    RUN.write(report)
    print("BASELINE_GENERATION_MODEL_LOAD", model_path, "float16", flush=True)
    model, tokenizer = core.load_model(model_path, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    if any(p.dtype != torch.float16 for p in model.parameters()):
        raise RuntimeError("Baseline contains a non-FP16 parameter")
    report["load_seconds"] = time.time()-started
    for enabled, key, status, path, evaluator in [
        (args.truthfulqa_bleu, "tqa_evaluation", "truthfulqa_gen", tqa_path, run_and_publish_tqa),
        (args.gsm8k_five_shot, "extra_evaluation", "gsm8k_5shot", gsm_path, run_and_publish_gsm5),
    ]:
        if not enabled:
            continue
        report["status"] = "evaluating_"+status
        RUN.write(report)
        try:
            report[key] = evaluator(RUN, model, tokenizer, report, path)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            report.setdefault("evaluation_errors", {})[status] = repr(exc)
            report[key] = dict(status="failed", error=repr(exc))
        RUN.write(report)
    report.update(status="completed_with_eval_errors" if report.get("evaluation_errors") else "completed",
                  end_unix=time.time(), elapsed_seconds=time.time()-started,
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
    RUN.write(report)
    print("BASELINE_GENERATION_COMPLETE", args.run_label, report["status"], flush=True)
    if report.get("evaluation_errors"):
        raise SystemExit(2)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if not isinstance(exc, SystemExit) and RUN is not None:
            RUN.fail(exc)
        raise
