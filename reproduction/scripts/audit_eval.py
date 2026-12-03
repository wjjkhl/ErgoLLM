#!/usr/bin/env python3
"""Offline, auditable lm-evaluation-harness adapter for the 2026-12-02 audit.

The original project is not modified. This module uses unmodified installed task
definitions and normal Hugging Face dataset caches. It does NOT monkeypatch
datasets.load_dataset, change labels, alter prompts, or average unlike metrics.
"""
from __future__ import annotations
import os
for _key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[_key] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import contextlib
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import socket
import time

ALL_TASKS = ["piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge",
             "openbookqa", "boolq", "sciq", "mathqa", "truthfulqa_mc2",
             "gsm8k", "lambada_openai", "wikitext"]

VERIFIED_DATASET_CACHE = Path(
    os.environ.get("HF_DATASETS_CACHE") or
    (Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "datasets")
).expanduser().resolve()

def configure_verified_dataset_cache():
    """Pin the exact cache whose full datasets passed the audit preflight.

    Updating both the environment and datasets.config also works after datasets
    was imported by the caller. No alternate dataset or task is substituted.
    """
    import datasets
    before = {
        "environment": os.environ.get("HF_DATASETS_CACHE"),
        "datasets_config": str(datasets.config.HF_DATASETS_CACHE),
    }
    if not VERIFIED_DATASET_CACHE.is_dir():
        raise RuntimeError("Verified audit dataset cache is unavailable: " +
                           str(VERIFIED_DATASET_CACHE))
    os.environ["HF_DATASETS_CACHE"] = str(VERIFIED_DATASET_CACHE)
    datasets.config.HF_DATASETS_CACHE = VERIFIED_DATASET_CACHE
    result = {"before": before, "resolved": str(VERIFIED_DATASET_CACHE),
              "dataset_loader_modified": False,
              "reason": "Use the user-selected local dataset cache; "
                        "preserve the standard task definitions."}
    print("AUDIT_DATASET_CACHE_ROUTE", json.dumps(result), flush=True)
    return result

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def _json_default(obj):
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except (TypeError, ValueError):
            pass
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)

def save_json(path, obj):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                    default=_json_default), encoding="utf-8")
    temporary.replace(path)

@contextlib.contextmanager
def offline_network():
    """Deny external IPv4/IPv6 connects; local IPC remains available."""
    original = socket.socket.connect
    def local_only(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            host = address[0] if isinstance(address, tuple) else str(address)
            if host not in ("127.0.0.1", "::1", "localhost"):
                raise RuntimeError("Network disabled for audit evaluation: " + str(host))
        return original(sock, address)
    socket.socket.connect = local_only
    try:
        yield
    finally:
        socket.socket.connect = original

def runtime_metadata(model=None, tokenizer=None):
    meta = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "packages": {},
        "offline_environment": {k: os.environ.get(k) for k in
                               ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
                                "TRANSFORMERS_OFFLINE", "CUDA_VISIBLE_DEVICES", "HF_DATASETS_CACHE")},
        "dataset_loader": "unmodified datasets.load_dataset; standard local HF cache",
        "network_policy": "external IPv4/IPv6 blocked; loopback/Unix IPC allowed",
        "script_sha256": sha256_file(__file__),
    }
    for package in ("torch", "transformers", "datasets", "lm_eval",
                    "accelerate", "numpy", "safetensors"):
        try:
            meta["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            meta["packages"][package] = None
    if model is not None:
        parameter = next(model.parameters())
        model_path = str(getattr(model.config, "_name_or_path", ""))
        meta["model"] = {
            "path": model_path,
            "class": type(model).__name__,
            "dtype": str(parameter.dtype),
            "device": str(parameter.device),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "attention_implementation": getattr(model.config, "_attn_implementation", None),
        }
        for filename in ("config.json", "model.safetensors.index.json",
                         "tokenizer_config.json", "tokenizer.json"):
            path = Path(model_path) / filename
            if path.is_file():
                meta["model"][filename + "_sha256"] = sha256_file(path)
        if parameter.device.type == "cuda":
            import torch
            meta["gpu"] = {"name": torch.cuda.get_device_name(parameter.device),
                           "total_memory_bytes":
                           torch.cuda.get_device_properties(parameter.device).total_memory}
    if tokenizer is not None:
        meta["tokenizer"] = {"class": type(tokenizer).__name__,
                             "path": str(tokenizer.name_or_path),
                             "bos_token_id": tokenizer.bos_token_id,
                             "eos_token_id": tokenizer.eos_token_id,
                             "pad_token_id": tokenizer.pad_token_id}
    return meta

def task_metadata(task, hash_files=True):
    data = {"dataset_path": task.config.dataset_path,
            "dataset_name": task.config.dataset_name,
            "default_num_fewshot": task.config.num_fewshot,
            "eval_doc_count": len(task.eval_docs),
            "splits": {}}
    for name, split in task.dataset.items():
        item = {"num_rows": len(split),
                "fingerprint": getattr(split, "_fingerprint", None),
                "features": str(split.features),
                "cache_files": []}
        for entry in split.cache_files:
            path = Path(entry["filename"])
            f = {"path": str(path), "size_bytes": path.stat().st_size}
            if hash_files:
                f["sha256"] = sha256_file(path)
            item["cache_files"].append(f)
        data["splits"][name] = item
    return data

def preflight(tasks=ALL_TASKS, output_path=None):
    cache_route = configure_verified_dataset_cache()
    from lm_eval.tasks import TaskManager, get_task_dict
    result = {"runtime": runtime_metadata(), "cache_routing": cache_route, "tasks": {}, "failures": {}}
    manager = TaskManager()
    with offline_network():
        for name in tasks:
            try:
                task = get_task_dict([name], task_manager=manager)[name]
                result["tasks"][name] = task_metadata(task)
                print("PREFLIGHT_READY", name, len(task.eval_docs),
                      "default_fewshot", task.config.num_fewshot, flush=True)
            except Exception as exc:
                result["failures"][name] = {"type": type(exc).__name__, "message": str(exc)}
                print("PREFLIGHT_FAILED", name, type(exc).__name__, str(exc), flush=True)
            save_json(output_path, result)
    return result

def run_audit_eval(model, tokenizer, tasks=("piqa",), output_path=None,
                   batch_size=4, num_fewshot=0, limit=None, seed=3047,
                   log_samples=False, bootstrap_iters=1000):
    """Evaluate a preloaded original or reconstructed model, one full task at a time.

    Returns standard results, n-samples, versions, configs dictionaries plus
    audit metadata and the harness raw result per task. Checkpoints after each task.
    limit=None is the full official evaluation split. Accuracy values are 0..1.
    Set log_samples=True when paired document-level records are required.
    """
    cache_route = configure_verified_dataset_cache()
    import torch
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager, get_task_dict
    model.eval()
    result = {
        "status": "running", "runtime": runtime_metadata(model, tokenizer),
        "cache_routing": cache_route,
        "protocol": {"tasks": list(tasks), "num_fewshot": int(num_fewshot),
                     "limit": limit, "seed": int(seed), "batch_size": batch_size,
                     "chat_template": False, "log_samples": bool(log_samples),
                     "bootstrap_iters": int(bootstrap_iters),
                     "dataset_loader_modified": False},
        "results": {}, "n-samples": {}, "versions": {}, "configs": {},
        "dataset_metadata": {}, "raw_by_task": {}, "seconds_by_task": {},
    }
    save_json(output_path, result)
    wrapped = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size,
                   device=str(next(model.parameters()).device))
    manager = TaskManager()
    with offline_network():
        for name in tasks:
            started = time.perf_counter()
            task = get_task_dict([name], task_manager=manager)[name]
            result["dataset_metadata"][name] = task_metadata(task)
            print("AUDIT_TASK_START", name, "full_docs", len(task.eval_docs),
                  "limit", limit, "num_fewshot", num_fewshot, flush=True)
            raw = lm_eval.simple_evaluate(
                model=wrapped, tasks=[task], num_fewshot=int(num_fewshot),
                batch_size=batch_size, limit=limit,
                bootstrap_iters=int(bootstrap_iters), log_samples=bool(log_samples),
                apply_chat_template=False, cache_requests=False,
                random_seed=int(seed), numpy_random_seed=int(seed),
                torch_random_seed=int(seed), fewshot_random_seed=int(seed),
                task_manager=manager)
            if raw is None:
                raise RuntimeError("lm_eval returned None for task " + name)
            for key in ("results", "n-samples", "versions", "configs"):
                result[key].update(raw.get(key, {}))
            result["raw_by_task"][name] = raw
            result["seconds_by_task"][name] = time.perf_counter() - started
            save_json(output_path, result)
            print("AUDIT_TASK_DONE", name,
                  json.dumps(raw.get("results", {}), default=_json_default),
                  "n_samples", raw.get("n-samples", {}), flush=True)
    result["status"] = "completed"
    result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if next(model.parameters()).device.type == "cuda":
        result["max_memory_allocated_bytes"] = torch.cuda.max_memory_allocated()
    save_json(output_path, result)
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--model_path")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tasks", nargs="+", default=["piqa"])
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_fewshot", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument("--memory_gib", type=float, default=30)
    parser.add_argument("--log_samples", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        result = preflight(args.tasks, args.output)
        raise SystemExit(0 if not result["failures"] else 2)
    if not args.model_path:
        parser.error("--model_path is required unless --preflight")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to exactly the assigned GPU.")
    fraction = min(0.95, args.memory_gib * 1024**3 /
                   torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.manual_seed(args.seed)
    print("AUDIT_MODEL_LOAD", args.model_path, args.dtype,
          "memory_cap_gib", args.memory_gib, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=getattr(torch, args.dtype),
        device_map={"": "cuda:0"}, attn_implementation="sdpa",
        local_files_only=True).eval()
    run_audit_eval(model, tokenizer, tasks=args.tasks, output_path=args.output,
                   batch_size=args.batch_size, num_fewshot=args.num_fewshot,
                   limit=args.limit, seed=args.seed, log_samples=args.log_samples)

if __name__ == "__main__":
    main()
