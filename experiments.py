#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments.py

Implements ACL paper experiments for:

RQ4 (Each innovation's necessity):
    - first-hit vs argmin search
    - transport (Gaussian inverse-CDF) vs no-transport baseline
    - row/rowcol scaling contribution
    - multi-stage residual coding contribution
    - constrained patch contribution
    - Rice coding contribution

RQ5 (Stability & sensitivity):
    - random seed variance
    - epsilon schedule sensitivity
    - patch cap sensitivity

RQ6 (Inference acceleration):
    - Full model decoding latency profiling (7 categories).
    - End-to-end overhead comparison (Load + Decode + Infer vs Load + Infer).

This script is built on top of your existing codebase:
  - compression_core.py
  - eval_adapter.py

IMPORTANT correctness note:
  When running multiple variants with decode/eval, the model weights are mutated.
  To avoid "compressing already-mutated weights", this script loads a *fresh model*
  for each variant/run in RQ4/RQ5.

Typical usage:
  python experiments.py rq4 --model_path /path/to/Meta-Llama-3-8B --after_root ./after_rq --do_eval
  python experiments.py rq5 --model_path /path/to/Meta-Llama-3-8B --after_root ./after_rq --do_eval \
      --seeds 3047 3048 3049 --patch_caps 0.0 0.05 0.10 0.15
  python experiments.py rq6 --model_path /path/to/Meta-Llama-3-8B --after_root ./after_rq \
      --bench_transfer --bench_generate --layer 0 --name self_attn.q_proj

Outputs:
  - JSON results + plots under after_root/plots/
  - Compressed artifacts under after_root/<rq>/<variant_name>/
"""

import os
import re
import json
import math
import time
import copy
import argparse
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt

import compression_core as core
import eval_adapter


# ============================================================
# Basic utilities
# ============================================================

def ensure_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required (compression search is CUDA-only).")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)


def seed_all(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))


def mkdir(p: str):
    os.makedirs(p, exist_ok=True)


def save_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def tensor_bytes(obj) -> int:
    if torch.is_tensor(obj):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tensor_bytes(v) for v in obj)
    return 0


def move_to_device(obj: Any, device: torch.device):
    """Recursively move all tensors in a nested structure to the specified device."""
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(v, device) for v in obj)
    return obj


def load_fresh_model_and_tokenizer(model_path: str, dtype: torch.dtype, device_map: str):
    """
    Load a fresh model+tokenizer. Needed when we decode/evaluate multiple variants
    to avoid compressing already-mutated weights.
    """
    model, tokenizer = core.load_model(model_path, torch_dtype=dtype, device_map=device_map)
    return model, tokenizer


def release_model(model):
    """Best-effort GPU memory cleanup between runs."""
    try:
        del model
    except Exception:
        pass
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def get_lm_eval_tasks(task_args):
    """
    Same mapping as main.py, plus allowing direct lm_eval task names.
    """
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
    """
    Convert lm_eval results into a task->metric_value dict using a preferred metric if present.
    Falls back to 'acc' then the first available metric.
    """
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


# ============================================================
# Variant compression with toggles (firsthit/transport/codec)
# ============================================================

@torch.no_grad()
def transport_linear(x_u01: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """
    "No-transport" baseline: map uniform -> centered uniform (matched variance),
    then scale to match (mu,sigma) only at second moment.
    """
    x = x_u01.clamp(1e-6, 1 - 1e-6).float()
    z = (2.0 * x - 1.0) * math.sqrt(3.0)  # makes std ~1
    y = mu.float() + sigma.float() * z
    return y.half()


@torch.no_grad()
def transport_dispatch(x_u01: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "gaussian":
        return core.transport_gaussian(x_u01, mu, sigma)
    elif kind == "linear":
        return transport_linear(x_u01, mu, sigma)
    else:
        raise ValueError(f"Unknown transport kind: {kind}")


@torch.no_grad()
def code_from_theta_variant(theta: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor,
                           x0: torch.Tensor, alpha: torch.Tensor,
                           transport_kind: str) -> torch.Tensor:
    x = torch.frac(x0[None, :].float() + theta[:, None].float() * alpha[None, :].float())
    return transport_dispatch(x, mu, sigma, transport_kind)  # fp16


@torch.no_grad()
def search_theta_firsthit_chunked_variant(
    Wg: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    x0: torch.Tensor,
    alpha: torch.Tensor,
    U: int,
    B: int,
    eps: float,
    refine_R: int,
    group_subchunk: int = 8192,
    transport_kind: str = "gaussian",
):
    """
    First-hit search with pluggable transport.
    Faithful copy of core.search_theta_firsthit_chunked, except using transport_dispatch.
    """
    device = Wg.device
    assert device.type == "cuda"
    G, K = Wg.shape
    eps2 = float(eps * eps)

    theta = torch.full((G,), -1, device=device, dtype=torch.int64)
    notfound = torch.ones(G, device=device, dtype=torch.bool)

    bestdist = torch.full((G,), float("inf"), device=device, dtype=torch.float32)
    besttheta = torch.zeros((G,), device=device, dtype=torch.int64)

    Wnorm_all = (Wg.float() ** 2).sum(dim=1)

    num_blocks = (U + B - 1) // B
    for bi in range(num_blocks):
        s = bi * B
        curB = min(B, U - s)

        x = core.orbit_block(s, curB, x0, alpha)
        C = transport_dispatch(x, mu, sigma, transport_kind)
        Cnorm = (C.float() ** 2).sum(dim=1)

        idx_nf_all = notfound.nonzero(as_tuple=False).flatten()
        if idx_nf_all.numel() == 0:
            break

        for st in range(0, idx_nf_all.numel(), group_subchunk):
            sub_ids = idx_nf_all[st:st + group_subchunk]
            Wsub = Wg[sub_ids]
            Wnorm = Wnorm_all[sub_ids]

            dot = torch.matmul(Wsub, C.t()).float()
            dist = (Wnorm[:, None] + Cnorm[None, :] - 2.0 * dot)

            block_min, block_arg = torch.min(dist, dim=1)
            better = block_min < bestdist[sub_ids]
            bestdist[sub_ids] = torch.where(better, block_min, bestdist[sub_ids])
            besttheta[sub_ids] = torch.where(better, (s + block_arg).to(torch.int64), besttheta[sub_ids])

            hit = dist <= eps2
            any_hit = hit.any(dim=1)
            if any_hit.any():
                chosen = any_hit.nonzero(as_tuple=False).flatten()
                first = hit.int().argmax(dim=1)

                if refine_R > 0:
                    first_c = first[chosen]
                    dist_c = dist[chosen]
                    offs = torch.arange(refine_R, device=device, dtype=torch.int64)[None, :]
                    cand = first_c[:, None] + offs
                    mask = cand < curB
                    cand_clip = cand.clamp(0, curB - 1)

                    gathered = dist_c.gather(1, cand_clip)
                    inf = torch.full_like(gathered, float("inf"))
                    gathered = torch.where(mask, gathered, inf)

                    _, arg_local = torch.min(gathered, dim=1)
                    best_idx = cand_clip.gather(1, arg_local[:, None]).squeeze(1)
                    new_theta = (s + best_idx).to(torch.int64)
                else:
                    new_theta = (s + first[chosen]).to(torch.int64)

                global_ids = sub_ids[chosen]
                theta[global_ids] = new_theta
                notfound[global_ids] = False

        if not notfound.any():
            break

    theta[theta < 0] = besttheta[theta < 0]
    return theta


@torch.no_grad()
def search_theta_argmin_chunked_variant(
    Wg: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    x0: torch.Tensor,
    alpha: torch.Tensor,
    U: int,
    B: int,
    group_subchunk: int = 8192,
    transport_kind: str = "gaussian",
) -> torch.Tensor:
    """
    Argmin baseline: scan all U codewords, return best theta.
    Uses the same transport (gaussian/linear) to build codewords.
    """
    device = Wg.device
    assert device.type == "cuda"
    G, K = Wg.shape

    bestdist = torch.full((G,), float("inf"), device=device, dtype=torch.float32)
    besttheta = torch.zeros((G,), device=device, dtype=torch.int64)
    Wnorm_all = (Wg.float() ** 2).sum(dim=1)

    num_blocks = (U + B - 1) // B
    for bi in range(num_blocks):
        s = bi * B
        curB = min(B, U - s)

        x = core.orbit_block(s, curB, x0, alpha)
        C = transport_dispatch(x, mu, sigma, transport_kind)
        Cnorm = (C.float() ** 2).sum(dim=1)

        for st in range(0, G, group_subchunk):
            ed = min(G, st + group_subchunk)
            Wsub = Wg[st:ed]
            Wnorm = Wnorm_all[st:ed]
            dot = torch.matmul(Wsub, C.t()).float()
            dist = (Wnorm[:, None] + Cnorm[None, :] - 2.0 * dot)

            block_min, block_arg = torch.min(dist, dim=1)
            cur_best = bestdist[st:ed]
            better = block_min < cur_best
            bestdist[st:ed] = torch.where(better, block_min, cur_best)
            besttheta[st:ed] = torch.where(better, (s + block_arg).to(torch.int64), besttheta[st:ed])

    return besttheta


@torch.no_grad()
def encode_theta_variant(theta: torch.Tensor, U: int, codec_mode: str):
    """
    Return (encoded_dict, payload_bytes)
    encoded_dict must be compatible with core.decode_theta_best.
    """
    if codec_mode == "best":
        return core.encode_theta_best(theta, U)
    if codec_mode == "fixed":
        m_fixed = int(math.ceil(math.log2(int(U))))
        packed = core.pack_fixed_bits_i32(theta.to(torch.int64), m_fixed)
        enc = {"codec": "fixed", "m": int(m_fixed), "packed": packed}
        return enc, int(packed.numel() * packed.element_size())
    if codec_mode == "rice":
        mean_theta = float(theta.float().mean().item())
        k_rice = max(0, min(16, int(round(math.log2(mean_theta + 1.0)))))
        unary_packed, unary_len, rem_packed = core.rice_encode(theta.to(torch.int64), int(k_rice))
        enc = {
            "codec": "rice",
            "k": int(k_rice),
            "unary_len": int(unary_len),
            "unary_packed": unary_packed,
            "rem_packed": rem_packed,
        }
        bytes_ = int(unary_packed.numel() * unary_packed.element_size()) + int(rem_packed.numel() * rem_packed.element_size())
        return enc, bytes_
    raise ValueError(f"Unknown codec_mode: {codec_mode}")


@torch.no_grad()
def compress_matrix_variant(
    W2d: torch.Tensor,
    K: int, U: int, B: int,
    eps_list: List[float], refine_list: List[int],
    seed: int, group_subchunk: int,
    target_max_abs: float,
    target_mean_abs: float,
    target_rmse: float,
    max_patch_ratio: float,
    scale_mode: str,
    scale_iters: int,
    scale_eps: float,
    # variant toggles
    search_mode: str = "firsthit",
    transport_kind: str = "gaussian",
    codec_mode: str = "best",
) -> Dict[str, Any]:
    """
    Faithful reproduction of core.compress_matrix with knobs for ablations.
    """
    assert W2d.is_cuda and W2d.ndim == 2
    device = W2d.device
    torch.manual_seed(int(seed))

    W = W2d.detach().to(torch.float16)
    out_dim, in_dim = W.shape
    orig_N = int(out_dim * in_dim)

    # scaling
    if scale_mode == "rowcol":
        row_s, col_s = core.compute_rowcol_scales(W, iters=int(scale_iters), eps=float(scale_eps))
        V = (W.float() / row_s[:, None].float() / col_s[None, :].float()).half()
    elif scale_mode == "row":
        row_s = torch.sqrt((W.float() * W.float()).mean(dim=1) + (float(scale_eps) ** 2)).half()
        col_s = torch.ones(in_dim, device=device, dtype=torch.float16)
        V = (W.float() / row_s[:, None].float()).half()
    elif scale_mode == "none":
        row_s = torch.ones(out_dim, device=device, dtype=torch.float16)
        col_s = torch.ones(in_dim, device=device, dtype=torch.float16)
        V = W
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    # flatten + pad to multiple K
    V_flat = V.flatten()
    padded_N = int(V_flat.numel())
    if padded_N % K != 0:
        pad = K - (padded_N % K)
        V_flat = torch.cat([V_flat, torch.zeros(pad, device=device, dtype=torch.float16)], dim=0)
        padded_N = int(V_flat.numel())

    G = padded_N // K
    Vg = V_flat.view(G, K).contiguous()

    # original W padded for error/patch
    W_flat = W.flatten()
    if padded_N > orig_N:
        W_flat = torch.cat([W_flat, torch.zeros(padded_N - orig_N, device=device, dtype=torch.float16)], dim=0)
    Wg = W_flat.view(G, K).contiguous()

    stages = []
    Rg = Vg
    Csum = torch.zeros_like(Vg, dtype=torch.float32)

    for (eps, refine_R) in zip(eps_list, refine_list):
        mu = Rg.float().mean(dim=0)
        sigma = Rg.float().std(dim=0) + 1e-6
        x0 = torch.rand(K, device=device, dtype=torch.float32)
        alpha = torch.rand(K, device=device, dtype=torch.float32)
        alpha = alpha / (alpha.norm() + 1e-12)

        if search_mode == "firsthit":
            theta = search_theta_firsthit_chunked_variant(
                Rg, mu, sigma, x0, alpha,
                U=int(U), B=int(B),
                eps=float(eps), refine_R=int(refine_R),
                group_subchunk=int(group_subchunk),
                transport_kind=str(transport_kind),
            )
        elif search_mode == "argmin":
            theta = search_theta_argmin_chunked_variant(
                Rg, mu, sigma, x0, alpha,
                U=int(U), B=int(B),
                group_subchunk=int(group_subchunk),
                transport_kind=str(transport_kind),
            )
        else:
            raise ValueError(f"Unknown search_mode: {search_mode}")

        C = code_from_theta_variant(theta, mu, sigma, x0, alpha, transport_kind=str(transport_kind)).float()
        Csum = Csum + C
        Rg = (Rg.float() - C).half()

        enc, enc_bytes = encode_theta_variant(theta, int(U), codec_mode=str(codec_mode))

        stages.append({
            "mu": mu.half(),
            "sigma": sigma.half(),
            "x0": x0,
            "alpha": alpha,
            "transport": str(transport_kind),
            "encoded": enc,
            "encoded_bytes_est": int(enc_bytes),
            "eps": float(eps),
            "refine_R": int(refine_R),
            "search_mode": str(search_mode),
            "codec_mode": str(codec_mode),
        })

    # reconstruct V -> W_hat in original space (pre-patch)
    Vg_hat = Csum.half()
    V_hat = Vg_hat.reshape(-1)[:orig_N].view(out_dim, in_dim).contiguous()
    W_hat = (V_hat.float() * row_s[:, None].float() * col_s[None, :].float()).half()

    W_hat_flat = W_hat.flatten()
    if padded_N > orig_N:
        W_hat_flat = torch.cat([W_hat_flat, torch.zeros(padded_N - orig_N, device=device, dtype=torch.float16)], dim=0)
    Wg_hat = W_hat_flat.view(G, K)

    err = (Wg_hat.float() - Wg.float())

    selected, final_targets, patch_stats = core.choose_patch_groups_capped(
        err,
        target_max_abs=float(target_max_abs),
        target_mean_abs=float(target_mean_abs),
        target_rmse=float(target_rmse),
        max_patch_ratio=float(max_patch_ratio),
    )
    out_idx = selected.nonzero(as_tuple=False).flatten().to(torch.int32)
    corr = (Wg.float() - Wg_hat.float()).half()
    corr_out = corr[out_idx.to(torch.int64)] if out_idx.numel() > 0 else torch.empty((0, K), device=device, dtype=torch.float16)

    payload = {
        "shape": [int(out_dim), int(in_dim)],
        "K": int(K), "U": int(U), "B": int(B),
        "orig_N": int(orig_N), "padded_N": int(padded_N),
        "scale_mode": str(scale_mode),
        "scale_iters": int(scale_iters),
        "scale_eps": float(scale_eps),
        "row_scale": row_s.half(),
        "col_scale": col_s.half(),
        "stages": stages,
        "patch": {"out_idx": out_idx, "corr": corr_out.half()},
        "targets_req": {
            "target_max_abs": float(target_max_abs),
            "target_mean_abs": float(target_mean_abs),
            "target_rmse": float(target_rmse),
            "max_patch_ratio": float(max_patch_ratio),
        },
        "targets_used": final_targets,
        "patch_stats": patch_stats,
        "variant": {
            "search_mode": str(search_mode),
            "transport_kind": str(transport_kind),
            "codec_mode": str(codec_mode),
        }
    }
    return payload


@torch.no_grad()
def decode_matrix_variant(payload: Dict[str, Any], device: torch.device) -> torch.Tensor:
    """
    Decode payload produced by compress_matrix_variant, honoring per-stage transport.
    """
    K = int(payload["K"])
    U = int(payload["U"])
    padded_N = int(payload["padded_N"])
    orig_N = int(payload["orig_N"])
    out_dim, in_dim = payload["shape"]
    G = padded_N // K

    row_s = payload["row_scale"].to(device).half()
    col_s = payload["col_scale"].to(device).half()

    Csum = torch.zeros((G, K), device=device, dtype=torch.float32)
    for st in payload["stages"]:
        mu = st["mu"].to(device).float()
        sigma = st["sigma"].to(device).float()
        x0 = st["x0"].to(device).float()
        alpha = st["alpha"].to(device).float()
        transport_kind = str(st.get("transport", payload.get("variant", {}).get("transport_kind", "gaussian")))

        theta = core.decode_theta_best(st["encoded"], U=int(U), G=int(G), device=device)
        C = code_from_theta_variant(theta, mu, sigma, x0, alpha, transport_kind=transport_kind).float()
        Csum += C

    Vg_hat = Csum.half()
    V_hat = Vg_hat.reshape(-1)[:orig_N].view(out_dim, in_dim).contiguous()
    W_hat = (V_hat.float() * row_s[:, None].float() * col_s[None, :].float()).half()

    # patch in W-space
    W_hat_flat = W_hat.flatten()
    if padded_N > orig_N:
        W_hat_flat = torch.cat([W_hat_flat, torch.zeros(padded_N - orig_N, device=device, dtype=torch.float16)], dim=0)
    Wg_hat = W_hat_flat.view(G, K)

    out_idx = payload["patch"]["out_idx"].to(device).to(torch.int64)
    corr = payload["patch"]["corr"].to(device).half()
    if out_idx.numel() > 0:
        Wg_hat[out_idx] = (Wg_hat[out_idx].float() + corr.float()).half()

    flat = Wg_hat.reshape(-1)[:orig_N]
    return flat.view(out_dim, in_dim).contiguous()


# ============================================================
# Model-level compression/decompression runners (subset aware)
# ============================================================

def iter_matrices_with_filter(model, matrix_regex: Optional[str] = None, matrix_limit: Optional[int] = None):
    mats = list(core.iter_model_2d_matrices(model))
    if len(mats) == 0:
        raise RuntimeError("No supported 2D weight matrices found by iter_model_2d_matrices().")
    if matrix_regex is None:
        sel = mats
    else:
        pat = re.compile(matrix_regex)
        sel = [(li, nm, w) for (li, nm, w) in mats if pat.search(f"layer{li}:{nm}")]
    if matrix_limit is not None:
        sel = sel[:int(matrix_limit)]
    return sel


@torch.no_grad()
def compress_all_and_save_variant(
    model,
    after_dir: str,
    cfg: Dict[str, Any],
    variant: Dict[str, Any],
    allow_overwrite: bool = False,
    matrix_regex: Optional[str] = None,
    matrix_limit: Optional[int] = None,
) -> Dict[str, Any]:
    mkdir(after_dir)
    mats = iter_matrices_with_filter(model, matrix_regex=matrix_regex, matrix_limit=matrix_limit)

    entries = []
    total_ms = 0.0
    total_decode_ms = 0.0

    for idx, (layer_i, name, w) in enumerate(mats):
        if w.device.type != "cuda":
            raise RuntimeError(f"{layer_i}/{name} weight not on CUDA: {w.device}. Use --device_map cuda.")

        save_name = f"layer{layer_i:02d}__{name.replace('.', '_')}.pt"
        save_path = os.path.join(after_dir, save_name)
        if os.path.exists(save_path) and (not allow_overwrite):
            payload_cpu = torch.load(save_path, map_location="cpu")
            ps = payload_cpu.get("patch_stats", {})
            entries.append({
                "layer": int(layer_i), "name": name, "file": save_name, "shape": list(w.shape),
                "patched_ratio": float(ps.get("patched_ratio", 0.0)),
                "remain_rmse": float(ps.get("remain_rmse", 0.0)),
                "remain_max_abs": float(ps.get("remain_max_abs", 0.0)),
            })
            continue

        with core.CUDATimer() as t:
            payload = compress_matrix_variant(
                W2d=w,
                K=int(cfg["K"]), U=int(cfg["U"]), B=int(cfg["B"]),
                eps_list=list(cfg["eps_list"]),
                refine_list=list(cfg["refine_list"]),
                seed=int(cfg["seed"]) + idx,
                group_subchunk=int(cfg["group_subchunk"]),
                target_max_abs=float(cfg["target_max_abs"]),
                target_mean_abs=float(cfg["target_mean_abs"]),
                target_rmse=float(cfg["target_rmse"]),
                max_patch_ratio=float(cfg["max_patch_ratio"]),
                scale_mode=str(cfg["scale_mode"]),
                scale_iters=int(cfg["scale_iters"]),
                scale_eps=float(cfg["scale_eps"]),
                search_mode=str(variant.get("search_mode", "firsthit")),
                transport_kind=str(variant.get("transport_kind", "gaussian")),
                codec_mode=str(variant.get("codec_mode", "best")),
            )
        total_ms += float(t.ms)

        with core.CUDATimer() as td:
            _ = decode_matrix_variant(payload, device=w.device)
        total_decode_ms += float(td.ms)

        payload_cpu = core._to_cpu(payload)
        payload_cpu["layer"] = int(layer_i)
        payload_cpu["name"] = str(name)
        torch.save(payload_cpu, save_path)

        ps = payload_cpu["patch_stats"]
        entries.append({
            "layer": int(layer_i), "name": name, "file": save_name, "shape": list(w.shape),
            "patched_ratio": float(ps["patched_ratio"]),
            "patched_groups": int(ps["patched_groups"]),
            "budget_groups": int(ps["budget_groups"]),
            "relax_steps": int(ps["relax_steps"]),
            "remain_max_abs": float(ps["remain_max_abs"]),
            "remain_mean_abs": float(ps["remain_mean_abs"]),
            "remain_rmse": float(ps["remain_rmse"]),
            "targets_used": payload_cpu.get("targets_used", {}),
        })

        if (idx + 1) % 10 == 0:
            print(f"[compress] {idx+1}/{len(mats)} avg {total_ms/(idx+1):.2f} ms/matrix | "
                  f"avg decode {total_decode_ms/(idx+1):.2f} ms/matrix | "
                  f"last patched_ratio={ps['patched_ratio']:.4f}")

    manifest = {
        "count": len(entries),
        "entries": entries,
        "cfg": cfg,
        "variant": variant,
        "matrix_regex": matrix_regex,
        "matrix_limit": matrix_limit,
    }
    manifest_path = os.path.join(after_dir, "manifest.json")
    save_json(manifest_path, manifest)

    # Summarize payload bytes
    disk_bytes = os.path.getsize(manifest_path)
    payload_bytes = 0
    theta_bytes = 0
    patch_bytes = 0
    scale_bytes = 0
    stats_bytes = 0

    for e in entries:
        fp = os.path.join(after_dir, e["file"])
        disk_bytes += os.path.getsize(fp)
        p = torch.load(fp, map_location="cpu")
        payload_bytes += tensor_bytes(p)
        scale_bytes += tensor_bytes(p.get("row_scale", None)) + tensor_bytes(p.get("col_scale", None))
        patch_bytes += tensor_bytes(p.get("patch", {}))
        for s in p.get("stages", []):
            theta_bytes += tensor_bytes(s.get("encoded", {}))
            stats_bytes += tensor_bytes({k: s.get(k) for k in ["mu","sigma","x0","alpha"] if k in s})

    summary = {
        "after_dir": after_dir,
        "num_matrices": len(entries),
        "avg_compress_ms": float(total_ms / max(1, len(entries))),
        "avg_decode_ms": float(total_decode_ms / max(1, len(entries))),
        "disk_bytes": int(disk_bytes),
        "payload_bytes": int(payload_bytes),
        "payload_breakdown": {
            "theta_bytes": int(theta_bytes),
            "patch_bytes": int(patch_bytes),
            "scale_bytes": int(scale_bytes),
            "stats_bytes": int(stats_bytes),
        },
    }
    save_json(os.path.join(after_dir, "summary.json"), summary)
    return summary


@torch.no_grad()
def decode_all_from_dir_and_load_variant(model, after_dir: str, matrix_regex: Optional[str] = None, matrix_limit: Optional[int] = None) -> Dict[str, Any]:
    manifest_path = os.path.join(after_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"manifest.json not found in {after_dir}")
    manifest = load_json(manifest_path)
    mp = {(e["layer"], e["name"]): e["file"] for e in manifest["entries"]}

    mats = iter_matrices_with_filter(model, matrix_regex=matrix_regex, matrix_limit=matrix_limit)
    total_ms = 0.0
    for idx, (layer_i, name, w) in enumerate(mats):
        file_path = os.path.join(after_dir, mp[(int(layer_i), str(name))])
        payload = torch.load(file_path, map_location="cpu")

        if w.device.type != "cuda":
            raise RuntimeError(f"{layer_i}/{name} target not on CUDA: {w.device}. Use --device_map cuda.")

        with core.CUDATimer() as t:
            W_hat = decode_matrix_variant(payload, device=w.device)
            w.copy_(W_hat.to(dtype=w.dtype))
        total_ms += float(t.ms)

        if (idx + 1) % 20 == 0:
            print(f"[decode] {idx+1}/{len(mats)} avg {total_ms/(idx+1):.2f} ms/matrix")

    return {"avg_decode_ms": float(total_ms / max(1, len(mats))), "num_matrices": len(mats)}


# ============================================================
# Plotting helpers
# ============================================================

def plot_bar_comparison(out_path: str, title: str, labels: List[str], values: List[float], ylabel: str):
    fig = plt.figure(figsize=(8, 3.8))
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


def plot_line(out_path: str, title: str, xs: List[float], ys: List[float], xlabel: str, ylabel: str):
    fig = plt.figure(figsize=(6.2, 3.8))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(xs, ys, marker="o", linewidth=2.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_box(out_path: str, title: str, data: Dict[str, List[float]], ylabel: str):
    fig = plt.figure(figsize=(7.0, 3.8))
    ax = fig.add_subplot(1, 1, 1)
    labels = list(data.keys())
    vals = [data[k] for k in labels]
    ax.boxplot(vals, labels=labels, showmeans=True)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


# ============================================================
# RQ4: Each innovation's necessity
# ============================================================

def run_rq4(args):
    ensure_cuda()
    seed_all(args.seed)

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

    # 6 innovation ablations
    variants = [
        ("full", {"search_mode": "firsthit", "transport_kind": "gaussian", "codec_mode": "best"}),
        ("no_firsthit_argmin", {"search_mode": "argmin", "transport_kind": "gaussian", "codec_mode": "best"}),
        ("no_transport_linear", {"search_mode": "firsthit", "transport_kind": "linear", "codec_mode": "best"}),
        ("no_rowcol_scaling", {"search_mode": "firsthit", "transport_kind": "gaussian", "codec_mode": "best", "override_scale_mode": "none"}),
        ("single_stage", {"search_mode": "firsthit", "transport_kind": "gaussian", "codec_mode": "best",
                          "override_eps_list": [args.eps_list[0]], "override_refine_list": [args.refine_list[0]]}),
        ("no_patch", {"search_mode": "firsthit", "transport_kind": "gaussian", "codec_mode": "best", "override_max_patch_ratio": 0.0}),
        ("no_rice_fixed", {"search_mode": "firsthit", "transport_kind": "gaussian", "codec_mode": "fixed"}),
    ]

    out_root = os.path.join(args.after_root, "rq4")
    mkdir(out_root)
    plot_root = os.path.join(args.after_root, "plots")
    mkdir(plot_root)

    all_results = []

    for vname, vopt in variants:
        print("\n" + "=" * 90)
        print(f"[RQ4] Variant: {vname}")
        print("=" * 90)

        model, tokenizer = load_fresh_model_and_tokenizer(args.model_path, dtype=torch_dtype, device_map=args.device_map)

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

        out_dir = os.path.join(out_root, vname)
        summ = compress_all_and_save_variant(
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
            decode_all_from_dir_and_load_variant(model, out_dir, matrix_regex=args.matrix_regex, matrix_limit=args.matrix_limit)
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

        res = {
            "variant": vname,
            "cfg": cfg,
            "variant_opts": variant,
            "summary": summ,
            "patched_ratio_mean": float(np.mean(patched_ratios)) if patched_ratios else 0.0,
            "patched_ratio_std": float(np.std(patched_ratios)) if patched_ratios else 0.0,
            "remain_rmse_mean": float(np.mean(remain_rmses)) if remain_rmses else 0.0,
            "remain_rmse_std": float(np.std(remain_rmses)) if remain_rmses else 0.0,
            "eval_primary": extract_primary_metric(eval_res, prefer=args.primary_metric),
        }
        save_json(os.path.join(out_dir, "rq4_result.json"), res)
        all_results.append(res)

        release_model(model)

    out_json = os.path.join(out_root, "rq4_all_results.json")
    save_json(out_json, all_results)

    labels = [r["variant"] for r in all_results]
    payload_mib = [r["summary"]["payload_bytes"] / (1024.0 * 1024.0) for r in all_results]
    plot_bar_comparison(os.path.join(plot_root, "rq4_payload_mib.png"),
                        "RQ4: Payload Size (MiB, selected matrices)", labels, payload_mib, ylabel="MiB")

    remain_rmse = [r["remain_rmse_mean"] for r in all_results]
    plot_bar_comparison(os.path.join(plot_root, "rq4_remain_rmse.png"),
                        "RQ4: Remaining RMSE after Patch (mean)", labels, remain_rmse, ylabel="RMSE")

    avg_ms = [r["summary"]["avg_compress_ms"] for r in all_results]
    plot_bar_comparison(os.path.join(plot_root, "rq4_avg_compress_ms.png"),
                        "RQ4: Avg GPU Compression Time per Matrix", labels, avg_ms, ylabel="ms/matrix")

    print("\n[RQ4] Done.")
    print(f"Consolidated results: {out_json}")
    print(f"Plots saved under: {plot_root}")


# ============================================================
# RQ5: Stability & sensitivity
# ============================================================

def parse_eps_schedules(schedules: List[str]) -> List[List[float]]:
    out = []
    for s in schedules:
        parts = [p.strip() for p in s.split(",") if p.strip() != ""]
        out.append([float(p) for p in parts])
    return out


def run_rq5(args):
    ensure_cuda()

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
    variant = {"search_mode": "firsthit", "transport_kind": "gaussian", "codec_mode": "best"}

    out_root = os.path.join(args.after_root, "rq5")
    mkdir(out_root)
    plot_root = os.path.join(args.after_root, "plots")
    mkdir(plot_root)

    results = {"seed": [], "eps_schedule": [], "patch_cap": []}

    # ---- A: seed variance ----
    for s in args.seeds:
        print("\n" + "=" * 90)
        print(f"[RQ5] Seed run: {s}")
        print("=" * 90)

        seed_all(int(s))
        model, tokenizer = load_fresh_model_and_tokenizer(args.model_path, dtype=torch_dtype, device_map=args.device_map)

        cfg = copy.deepcopy(base_cfg)
        cfg["seed"] = int(s)

        out_dir = os.path.join(out_root, f"seed_{s}")
        summ = compress_all_and_save_variant(model, out_dir, cfg, variant,
                                            allow_overwrite=args.overwrite,
                                            matrix_regex=args.matrix_regex,
                                            matrix_limit=args.matrix_limit)

        eval_res = None
        if args.do_eval:
            decode_all_from_dir_and_load_variant(model, out_dir, matrix_regex=args.matrix_regex, matrix_limit=args.matrix_limit)
            eval_res = eval_adapter.run_lm_eval_harness(model, tokenizer, tasks, batch_size=eval_bs, limit=args.max_samples)

        manifest = load_json(os.path.join(out_dir, "manifest.json"))
        patched_ratios = [float(e.get("patched_ratio", 0.0)) for e in manifest["entries"]]
        remain_rmses = [float(e.get("remain_rmse", 0.0)) for e in manifest["entries"]]

        res = {
            "seed": int(s),
            "summary": summ,
            "patched_ratio_mean": float(np.mean(patched_ratios)) if patched_ratios else 0.0,
            "remain_rmse_mean": float(np.mean(remain_rmses)) if remain_rmses else 0.0,
            "eval_primary": extract_primary_metric(eval_res, prefer=args.primary_metric),
        }
        save_json(os.path.join(out_dir, "rq5_seed_result.json"), res)
        results["seed"].append(res)

        release_model(model)

    # ---- B: eps schedule ----
    eps_schedules = parse_eps_schedules(args.eps_schedules)
    for i, sch in enumerate(eps_schedules):
        print("\n" + "=" * 90)
        print(f"[RQ5] Epsilon schedule run: {sch}")
        print("=" * 90)

        seed_all(int(args.seed))
        model, tokenizer = load_fresh_model_and_tokenizer(args.model_path, dtype=torch_dtype, device_map=args.device_map)

        cfg = copy.deepcopy(base_cfg)
        cfg["eps_list"] = list(sch)
        if len(cfg["refine_list"]) != len(cfg["eps_list"]):
            cfg["refine_list"] = [cfg["refine_list"][0]] * len(cfg["eps_list"])

        out_dir = os.path.join(out_root, f"eps_{i}_" + "_".join([f"{x:g}" for x in sch]))
        summ = compress_all_and_save_variant(model, out_dir, cfg, variant,
                                            allow_overwrite=args.overwrite,
                                            matrix_regex=args.matrix_regex,
                                            matrix_limit=args.matrix_limit)

        eval_res = None
        if args.do_eval:
            decode_all_from_dir_and_load_variant(model, out_dir, matrix_regex=args.matrix_regex, matrix_limit=args.matrix_limit)
            eval_res = eval_adapter.run_lm_eval_harness(model, tokenizer, tasks, batch_size=eval_bs, limit=args.max_samples)

        manifest = load_json(os.path.join(out_dir, "manifest.json"))
        patched_ratios = [float(e.get("patched_ratio", 0.0)) for e in manifest["entries"]]
        remain_rmses = [float(e.get("remain_rmse", 0.0)) for e in manifest["entries"]]

        res = {
            "eps_schedule": sch,
            "summary": summ,
            "patched_ratio_mean": float(np.mean(patched_ratios)) if patched_ratios else 0.0,
            "remain_rmse_mean": float(np.mean(remain_rmses)) if remain_rmses else 0.0,
            "eval_primary": extract_primary_metric(eval_res, prefer=args.primary_metric),
        }
        save_json(os.path.join(out_dir, "rq5_eps_result.json"), res)
        results["eps_schedule"].append(res)

        release_model(model)

    # ---- C: patch cap ----
    for cap in args.patch_caps:
        print("\n" + "=" * 90)
        print(f"[RQ5] Patch cap run: {cap}")
        print("=" * 90)

        seed_all(int(args.seed))
        model, tokenizer = load_fresh_model_and_tokenizer(args.model_path, dtype=torch_dtype, device_map=args.device_map)

        cfg = copy.deepcopy(base_cfg)
        cfg["max_patch_ratio"] = float(cap)

        out_dir = os.path.join(out_root, f"patchcap_{cap:g}")
        summ = compress_all_and_save_variant(model, out_dir, cfg, variant,
                                            allow_overwrite=args.overwrite,
                                            matrix_regex=args.matrix_regex,
                                            matrix_limit=args.matrix_limit)

        eval_res = None
        if args.do_eval:
            decode_all_from_dir_and_load_variant(model, out_dir, matrix_regex=args.matrix_regex, matrix_limit=args.matrix_limit)
            eval_res = eval_adapter.run_lm_eval_harness(model, tokenizer, tasks, batch_size=eval_bs, limit=args.max_samples)

        manifest = load_json(os.path.join(out_dir, "manifest.json"))
        patched_ratios = [float(e.get("patched_ratio", 0.0)) for e in manifest["entries"]]
        remain_rmses = [float(e.get("remain_rmse", 0.0)) for e in manifest["entries"]]

        res = {
            "patch_cap": float(cap),
            "summary": summ,
            "patched_ratio_mean": float(np.mean(patched_ratios)) if patched_ratios else 0.0,
            "remain_rmse_mean": float(np.mean(remain_rmses)) if remain_rmses else 0.0,
            "eval_primary": extract_primary_metric(eval_res, prefer=args.primary_metric),
        }
        save_json(os.path.join(out_dir, "rq5_patchcap_result.json"), res)
        results["patch_cap"].append(res)

        release_model(model)

    out_json = os.path.join(out_root, "rq5_all_results.json")
    save_json(out_json, results)

    # Plots (non-empty only)
    if len(results["patch_cap"]) >= 2:
        xs = [r["patch_cap"] for r in results["patch_cap"]]
        ys = [r["remain_rmse_mean"] for r in results["patch_cap"]]
        plot_line(os.path.join(plot_root, "rq5_patchcap_remain_rmse.png"),
                  "RQ5: Patch Cap Sensitivity (Remaining RMSE)", xs, ys,
                  xlabel="max_patch_ratio", ylabel="RMSE")
        ys2 = [r["summary"]["payload_bytes"] / (1024.0 * 1024.0) for r in results["patch_cap"]]
        plot_line(os.path.join(plot_root, "rq5_patchcap_payload_mib.png"),
                  "RQ5: Patch Cap Sensitivity (Payload MiB)", xs, ys2,
                  xlabel="max_patch_ratio", ylabel="MiB")

    print("\n[RQ5] Done.")
    print(f"Consolidated results: {out_json}")
    print(f"Plots saved under: {plot_root}")


# ============================================================
# RQ6: Inference acceleration
# ============================================================

@torch.no_grad()
def benchmark_generate_tps(
    model,
    tokenizer,
    batch_size: int,
    prompt_len: int,
    new_tokens: int,
    warmup: int = 1,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    vocab = getattr(tokenizer, "vocab_size", None) or 128000
    input_ids = torch.randint(low=0, high=vocab, size=(batch_size, prompt_len), device=device, dtype=torch.long)

    for _ in range(int(warmup)):
        _ = model.generate(input_ids, max_new_tokens=int(new_tokens), do_sample=False, use_cache=True)
        torch.cuda.synchronize()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = model.generate(input_ids, max_new_tokens=int(new_tokens), do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    total_new = int(batch_size * new_tokens)
    tps = float(total_new / max(1e-9, dt))
    return {"tokens_per_sec": tps, "seconds": float(dt), "batch_size": int(batch_size), "prompt_len": int(prompt_len), "new_tokens": int(new_tokens)}


def run_rq6(args):
    ensure_cuda()
    seed_all(args.seed)

    # ... Define Categories ...
    target_categories = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
    ]

    # 1. Measure Baseline Load Time
    print("Measuring Baseline Load Time...")
    t0 = time.perf_counter()
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    model, tokenizer = core.load_model(args.model_path, torch_dtype=dtype_map[args.dtype], device_map=args.device_map)
    t_load = time.perf_counter() - t0
    print(f"Baseline Load Time: {t_load:.4f} s")

    # 2. Measure Baseline Inference Time
    print("Measuring Baseline Inference Time...")
    # Use args for batch/len
    gen_stats = benchmark_generate_tps(
        model, tokenizer,
        batch_size=int(args.gen_batch_size),
        prompt_len=int(args.gen_prompt_len),
        new_tokens=int(args.gen_new_tokens),
        warmup=1
    )
    t_infer = gen_stats["seconds"]
    print(f"Baseline Inference Time: {t_infer:.4f} s")

    t_base_total = t_load + t_infer
    print(f"Total Baseline End-to-End Time: {t_base_total:.4f} s")

    # 3. Profile Decode Time for All Matrices
    print("Profiling Decode Time for all 224 matrices...")
    
    # Configuration for compression (needed to generate payload)
    cfg = {
        "K": args.K, "U": args.U, "B": args.B,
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
    
    category_times = {c: [] for c in target_categories}
    total_decode_time = 0.0
    
    # Iterate all matrices
    mats = list(core.iter_model_2d_matrices(model))
    
    # Pre-warm GPU
    torch.cuda.synchronize()
    
    for idx, (layer_i, name, w) in enumerate(mats):
        # Identify category
        cat = None
        for c in target_categories:
            if str(name).endswith(c): # name is usually just "self_attn.q_proj"
                 if str(name) == c:
                     cat = c
                     break
        if cat is None:
            # Fallback or skip? Llama3 structure is fixed, should match.
            continue

        if w.device.type != "cuda":
             w = w.to("cuda") # Ensure cuda for bench

        # Compress to get payload (overhead not counted in decode time)
        # We use a fast setting or the requested setting? Requested is safer for accuracy.
        payload = compress_matrix_variant(
            W2d=w,
            K=int(cfg["K"]), U=int(cfg["U"]), B=int(cfg["B"]),
            eps_list=list(cfg["eps_list"]),
            refine_list=list(cfg["refine_list"]),
            seed=int(cfg["seed"]),
            group_subchunk=int(cfg["group_subchunk"]),
            target_max_abs=float(cfg["target_max_abs"]),
            target_mean_abs=float(cfg["target_mean_abs"]),
            target_rmse=float(cfg["target_rmse"]),
            max_patch_ratio=float(cfg["max_patch_ratio"]),
            scale_mode=str(cfg["scale_mode"]),
            scale_iters=int(cfg["scale_iters"]),
            scale_eps=float(cfg["scale_eps"]),
            search_mode="firsthit",
            transport_kind="gaussian",
            codec_mode="best"
        )
        
        # Benchmark Decode
        # Ensure payload on GPU
        payload_gpu = move_to_device(payload, w.device)
        
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        _ = decode_matrix_variant(payload_gpu, device=w.device)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t_start
        
        category_times[cat].append(dt)
        total_decode_time += dt
        
        print(f"[{idx+1}/{len(mats)}] {name} decode: {dt*1000:.2f} ms")

    # 4. Calculate Averages and Save
    avg_times = {}
    for cat, times in category_times.items():
        if len(times) > 0:
            avg_times[cat] = float(np.mean(times))
        else:
            avg_times[cat] = 0.0
            
    # 5. E2E Comparison
    # "端到端额外增加的时间" = total_decode_time
    overhead_ratio = total_decode_time / t_base_total
    
    results = {
        "baseline": {
            "load_seconds": t_load,
            "infer_seconds": t_infer,
            "total_seconds": t_base_total
        },
        "ours_overhead": {
            "total_decode_seconds": total_decode_time,
            "overhead_ratio": overhead_ratio
        },
        "category_averages_ms": {k: v * 1000.0 for k, v in avg_times.items()},
        "all_matrix_times_ms": {k: [t * 1000.0 for t in v] for k, v in category_times.items()}
    }
    
    # Save JSON
    out_root = os.path.join(args.after_root, "rq6")
    mkdir(out_root)
    plot_root = os.path.join(args.after_root, "plots")
    mkdir(plot_root)
    
    save_json(os.path.join(out_root, "rq6_full_profile.json"), results)
    
    # 6. Visualization
    cats = list(avg_times.keys())
    # Sort for consistency
    cats_sorted = sorted(cats)
    vals = [avg_times[c] * 1000.0 for c in cats_sorted] # ms
    
    plot_bar_comparison(
        os.path.join(plot_root, "rq6_decode_time_per_category.png"),
        "Average Decode Time per Category (ms)",
        cats_sorted,
        vals,
        "Time (ms)"
    )
    
    print("\n" + "="*50)
    print(f"RQ6 Complete.")
    print(f"Baseline Total: {t_base_total:.4f}s")
    print(f"Ours Decode Overhead: {total_decode_time:.4f}s")
    print(f"Overhead Ratio: {overhead_ratio:.4%}")
    print("="*50)


# ============================================================
# CLI
# ============================================================

def build_arg_parser():
    p = argparse.ArgumentParser("Experiments for ACL submission (RQ4-6).")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_shared(sp):
        sp.add_argument("--model_path", type=str, required=True)
        sp.add_argument("--after_root", type=str, required=True)
        sp.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
        sp.add_argument("--device_map", type=str, default="cuda", choices=["cuda", "auto"])
        sp.add_argument("--overwrite", action="store_true")

        sp.add_argument("--tasks", nargs="+", default=["piqa"])
        sp.add_argument("--eval_batch_size", type=str, default="1")
        sp.add_argument("--max_samples", type=int, default=None)
        sp.add_argument("--do_eval", action="store_true")
        sp.add_argument("--primary_metric", type=str, default="acc_norm")

        # Subset control
        sp.add_argument("--matrix_regex", type=str, default=None,
                        help="Regex over 'layer{idx}:<name>' to select matrices, e.g. 'layer0:.*q_proj'")
        sp.add_argument("--matrix_limit", type=int, default=None, help="Limit number of matrices for quick runs.")

        # Compression hyperparams
        sp.add_argument("--K", type=int, default=4)
        sp.add_argument("--U", type=int, default=16384)
        sp.add_argument("--B", type=int, default=4096)
        sp.add_argument("--eps_list", type=float, nargs="+", default=[0.15, 0.08, 0.05])
        sp.add_argument("--refine_list", type=int, nargs="+", default=[64, 64, 64])
        sp.add_argument("--seed", type=int, default=3047)
        sp.add_argument("--group_subchunk", type=int, default=8192)

        # Scaling
        sp.add_argument("--scale_mode", type=str, default="rowcol", choices=["rowcol", "row", "none"])
        sp.add_argument("--scale_iters", type=int, default=1)
        sp.add_argument("--scale_eps", type=float, default=1e-6)

        # Patch constraints
        sp.add_argument("--target_max_abs", type=float, default=0.004)
        sp.add_argument("--target_mean_abs", type=float, default=5e-4)
        sp.add_argument("--target_rmse", type=float, default=8e-4)
        sp.add_argument("--max_patch_ratio", type=float, default=0.15)

    sp4 = sub.add_parser("rq4", help="RQ4: ablation for each innovation point.")
    add_shared(sp4)

    sp5 = sub.add_parser("rq5", help="RQ5: stability and sensitivity analysis.")
    add_shared(sp5)
    sp5.add_argument("--seeds", type=int, nargs="+", default=[3047, 3048, 3049])
    sp5.add_argument("--eps_schedules", type=str, nargs="+",
                     default=["0.15,0.08,0.05", "0.18,0.10", "0.12,0.06,0.03"])
    sp5.add_argument("--patch_caps", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.15])

    sp6 = sub.add_parser("rq6", help="RQ6: speed benchmarks.")
    add_shared(sp6)
    sp6.add_argument("--gen_batch_size", type=int, default=1)
    sp6.add_argument("--gen_prompt_len", type=int, default=128)
    sp6.add_argument("--gen_new_tokens", type=int, default=128)

    return p


def main():
    args = build_arg_parser().parse_args()
    if args.cmd == "rq4":
        run_rq4(args)
    elif args.cmd == "rq5":
        run_rq5(args)
    elif args.cmd == "rq6":
        run_rq6(args)
    else:
        raise ValueError(args.cmd)


if __name__ == "__main__":
    main()