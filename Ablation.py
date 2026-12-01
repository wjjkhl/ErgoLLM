#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ablation.py

Implements Section 3.5 Ablation experiments as 6 groups (one per innovation):

  (1) First-hit search
  (2) Transport (Gaussian inverse-CDF)
  (3) Row/Col scaling
  (4) Multi-stage residual coding
  (5) Constrained patch
  (6) Rice coding (entropy coding of theta)

This script runs the full baseline and then ablates each component, producing:
  - JSON logs for each run
  - a consolidated JSON + CSV
  - a LaTeX table snippet for the paper
  - summary plots (payload MiB, RMSE, task score)

It builds on top of your existing code:
  - compression_core.py
  - eval_adapter.py
and reuses the implementation from experiments.py for correctness.

Usage:
  python Ablation.py --model_path /path/to/Meta-Llama-3-8B --after_root ./after_ablation --do_eval \
      --tasks piqa hellaswag --eval_batch_size 1 --max_samples 200

For quick debugging (compress only a few matrices):
  python Ablation.py ... --matrix_limit 8 --matrix_regex "layer0:.*q_proj"

Notes:
  - To avoid compressing mutated weights, we load a fresh model for each variant.
"""

import os
import csv
import json
import copy
import argparse
from typing import Dict, Any, List, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt

import compression_core as core
import eval_adapter

# Reuse the robust ablation-capable compression implementation from experiments.py
import experiments as exp


def mkdir(p: str):
    os.makedirs(p, exist_ok=True)


# --- FIX START: Robust JSON Encoder for NumPy 2.0+ ---
class ExtendedEncoder(json.JSONEncoder):
    def default(self, obj):
        # Use abstract base classes to handle all numpy integer/float types
        # accurately without hitting deprecated aliases like np.float_
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.dtype,)):
            return str(obj)
        elif isinstance(obj, (torch.dtype,)):
            return str(obj)
        elif isinstance(obj, (torch.device,)):
            return str(obj)
        return super().default(obj)
# --- FIX END ---


def save_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        # Use the custom encoder here
        json.dump(obj, f, ensure_ascii=False, indent=2, cls=ExtendedEncoder)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_lm_eval_tasks(task_args):
    mapping = {
        "wiki": "wikitext",
        "lmb": "lambada_openai",
        "piqa": "piqa",
        "hella": "hellaswag",
        "wino": "winogrande",
        "arc-e": "arc_easy",
        "arc-c": "arc_challenge",
        "boolq": "boolq",
        "obqa": "openbookqa",
        "sciq": "sciq"
    }
    if not task_args:
        return ["piqa"]
    final = []
    for t in task_args:
        tl = t.lower()
        final.append(mapping.get(tl, t))
    return final


def extract_primary_metric(eval_results: Dict[str, Any], prefer: str = "acc_norm") -> Dict[str, float]:
    out = {}
    if eval_results is None:
        return out
    results = eval_results.get("results", {})
    for task, metrics in results.items():
        if prefer in metrics:
            out[task] = float(metrics[prefer])
        elif "acc" in metrics:
            out[task] = float(metrics["acc"])
        else:
            if len(metrics) > 0:
                k0 = next(iter(metrics.keys()))
                out[task] = float(metrics[k0])
    return out


def mean_metric(d: Dict[str, float]) -> float:
    if not d:
        return float("nan")
    return float(np.mean(list(d.values())))


def plot_bar(out_path: str, title: str, labels: List[str], values: List[float], ylabel: str):
    fig = plt.figure(figsize=(9.5, 3.8))
    ax = fig.add_subplot(1, 1, 1)
    x = np.arange(len(labels))
    ax.bar(x, values, edgecolor="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def to_latex_table(rows: List[Dict[str, Any]]) -> str:
    """
    Create a compact LaTeX table snippet for the paper.
    """
    headers = ["Variant", "Payload(MiB)", "Patch(%)", "RemainRMSE", "EvalMean"]
    lines = []
    lines.append("\\begin{tabular}{lrrrr}")
    lines.append("\\toprule")
    lines.append(" & ".join(headers) + " \\\\")
    lines.append("\\midrule")
    for r in rows:
        lines.append(
            f"{r['variant']} & {r['payload_mib']:.2f} & {r['patched_ratio_mean']*100.0:.2f} & "
            f"{r['remain_rmse_mean']:.3e} & {r['eval_mean']:.4f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def build_parser():
    p = argparse.ArgumentParser("Section 3.5 Ablation suite (6 groups).")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--after_root", type=str, required=True)
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--device_map", type=str, default="cuda", choices=["cuda", "auto"])
    p.add_argument("--overwrite", action="store_true")

    p.add_argument("--tasks", nargs="+", default=["piqa"])
    p.add_argument("--eval_batch_size", type=str, default="1")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--do_eval", action="store_true")
    p.add_argument("--primary_metric", type=str, default="acc_norm")

    # Subset
    p.add_argument("--matrix_regex", type=str, default=None,
                   help="Regex over 'layer{idx}:<name>' to select matrices.")
    p.add_argument("--matrix_limit", type=int, default=None)

    # Baseline compression params (same defaults as experiments.py)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--U", type=int, default=16384)
    p.add_argument("--B", type=int, default=4096)
    p.add_argument("--eps_list", type=float, nargs="+", default=[0.15, 0.08, 0.05])
    p.add_argument("--refine_list", type=int, nargs="+", default=[64, 64, 64])
    p.add_argument("--seed", type=int, default=3047)
    p.add_argument("--group_subchunk", type=int, default=8192)

    p.add_argument("--scale_mode", type=str, default="rowcol", choices=["rowcol", "row", "none"])
    p.add_argument("--scale_iters", type=int, default=1)
    p.add_argument("--scale_eps", type=float, default=1e-6)

    p.add_argument("--target_max_abs", type=float, default=0.004)
    p.add_argument("--target_mean_abs", type=float, default=5e-4)
    p.add_argument("--target_rmse", type=float, default=8e-4)
    p.add_argument("--max_patch_ratio", type=float, default=0.15)

    return p


def main():
    exp.ensure_cuda()
    args = build_parser().parse_args()
    mkdir(args.after_root)
    plot_root = os.path.join(args.after_root, "plots")
    mkdir(plot_root)

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]
    tasks = get_lm_eval_tasks(args.tasks)
    eval_bs = int(args.eval_batch_size) if str(args.eval_batch_size).isdigit() else "auto"

    base_cfg = {
        "K": args.K,
        "U": args.U,
        "B": args.B,
        "eps_list": list(args.eps_list),
        "refine_list": list(args.refine_list),
        "seed": args.seed,
        "group_subchunk": args.group_subchunk,
        "target_max_abs": args.target_max_abs,
        "target_mean_abs": args.target_mean_abs,
        "target_rmse": args.target_rmse,
        "max_patch_ratio": args.max_patch_ratio,
        "scale_mode": args.scale_mode,
        "scale_iters": args.scale_iters,
        "scale_eps": args.scale_eps,
    }

    # Baseline + 6 ablations (one per innovation)
    suite = [
        ("Full", dict(search_mode="firsthit", transport_kind="gaussian", codec_mode="best")),

        ("-FirstHit", dict(search_mode="argmin", transport_kind="gaussian", codec_mode="best")),
        ("-Transport", dict(search_mode="firsthit", transport_kind="linear", codec_mode="best")),

        ("-Scaling", dict(search_mode="firsthit", transport_kind="gaussian", codec_mode="best", override_scale_mode="none")),
        ("-MultiStage", dict(search_mode="firsthit", transport_kind="gaussian", codec_mode="best",
                             override_eps_list=[args.eps_list[0]], override_refine_list=[args.refine_list[0]])),

        ("-Patch", dict(search_mode="firsthit", transport_kind="gaussian", codec_mode="best", override_max_patch_ratio=0.0)),
        ("-Rice", dict(search_mode="firsthit", transport_kind="gaussian", codec_mode="fixed")),
    ]

    results_rows = []

    for vname, vopt in suite:
        print("\n" + "=" * 90)
        print(f"[Ablation] Running: {vname}")
        print("=" * 90)

        # Fresh model for each run
        model, tokenizer = exp.load_fresh_model_and_tokenizer(args.model_path, dtype=torch_dtype, device_map=args.device_map)

        cfg = copy.deepcopy(base_cfg)
        if "override_scale_mode" in vopt:
            cfg["scale_mode"] = vopt["override_scale_mode"]
        if "override_eps_list" in vopt:
            cfg["eps_list"] = list(vopt["override_eps_list"])
        if "override_refine_list" in vopt:
            cfg["refine_list"] = list(vopt["override_refine_list"])
        if "override_max_patch_ratio" in vopt:
            cfg["max_patch_ratio"] = float(vopt["override_max_patch_ratio"])

        variant = {k: vopt[k] for k in ["search_mode", "transport_kind", "codec_mode"] if k in vopt}

        out_dir = os.path.join(args.after_root, "ablation_runs", vname.replace(" ", "_"))
        mkdir(out_dir)

        summ = exp.compress_all_and_save_variant(
            model=model,
            after_dir=out_dir,
            cfg=cfg,
            variant=variant,
            allow_overwrite=args.overwrite,
            matrix_regex=args.matrix_regex,
            matrix_limit=args.matrix_limit,
        )

        eval_res = None
        if args.do_eval:
            exp.decode_all_from_dir_and_load_variant(model=model, after_dir=out_dir,
                                                     matrix_regex=args.matrix_regex, matrix_limit=args.matrix_limit)
            eval_res = eval_adapter.run_lm_eval_harness(
                model=model,
                tokenizer=tokenizer,
                tasks=tasks,
                batch_size=eval_bs,
                limit=args.max_samples,
            )

        manifest = load_json(os.path.join(out_dir, "manifest.json"))
        patched_ratios = [float(e.get("patched_ratio", 0.0)) for e in manifest["entries"]]
        remain_rmses = [float(e.get("remain_rmse", 0.0)) for e in manifest["entries"]]

        eval_primary = extract_primary_metric(eval_res, prefer=args.primary_metric)
        row = {
            "variant": vname,
            "payload_mib": float(summ["payload_bytes"] / (1024.0 * 1024.0)),
            "disk_mib": float(summ["disk_bytes"] / (1024.0 * 1024.0)),
            "avg_compress_ms": float(summ["avg_compress_ms"]),
            "avg_decode_ms": float(summ["avg_decode_ms"]),
            "patched_ratio_mean": float(np.mean(patched_ratios)) if patched_ratios else 0.0,
            "remain_rmse_mean": float(np.mean(remain_rmses)) if remain_rmses else 0.0,
            "eval_mean": float(mean_metric(eval_primary)),
        }
        results_rows.append(row)
        save_json(os.path.join(out_dir, "ablation_result.json"), {
            "variant": vname,
            "cfg": cfg,
            "variant_opts": variant,
            "summary": summ,
            "patched_ratio_mean": row["patched_ratio_mean"],
            "remain_rmse_mean": row["remain_rmse_mean"],
            "eval_primary": eval_primary,
            "eval_raw": eval_res,
        })

        exp.release_model(model)

    # Consolidate
    out_json = os.path.join(args.after_root, "ablation_results.json")
    save_json(out_json, results_rows)

    out_csv = os.path.join(args.after_root, "ablation_summary.csv")
    fieldnames = ["variant", "payload_mib", "disk_mib", "avg_compress_ms", "avg_decode_ms",
                  "patched_ratio_mean", "remain_rmse_mean", "eval_mean"]
    write_csv(out_csv, results_rows, fieldnames)

    # LaTeX table
    out_tex = os.path.join(args.after_root, "ablation_table.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(to_latex_table(results_rows))

    # Plots
    labels = [r["variant"] for r in results_rows]
    plot_bar(os.path.join(plot_root, "ablation_payload_mib.png"),
             "Ablation: Payload Size (MiB)", labels,
             [r["payload_mib"] for r in results_rows], ylabel="MiB")

    plot_bar(os.path.join(plot_root, "ablation_remain_rmse.png"),
             "Ablation: Remaining RMSE (mean)", labels,
             [r["remain_rmse_mean"] for r in results_rows], ylabel="RMSE")

    if args.do_eval:
        plot_bar(os.path.join(plot_root, "ablation_eval_mean.png"),
                 f"Ablation: Eval Mean ({args.primary_metric} / fallback)", labels,
                 [r["eval_mean"] for r in results_rows], ylabel="score")

    print("\n" + "=" * 90)
    print("[Ablation] Done.")
    print(f"JSON:   {out_json}")
    print(f"CSV:    {out_csv}")
    print(f"LaTeX:  {out_tex}")
    print(f"Plots:  {plot_root}")
    print("=" * 90)


if __name__ == "__main__":
    main()