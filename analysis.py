#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analysis.py

Mechanism analysis (two analyses + visualizations) built on top of the provided
codebase (compression_core.py + experiments.py).

This version FIXES the issue you observed:
  - The overall θ distribution from first-hit can look "non-geometric" because
    it is typically a MIXTURE:
       (i) groups that actually HIT within ε  -> true hitting-time samples;
      (ii) groups that NEVER HIT within ε     -> fall back to argmin (≈uniform).

Therefore, Analysis 1 is redesigned to:
  1) explicitly separate HIT vs MISS groups;
  2) fit a *TRUNCATED geometric* model on HIT-only θ (since θ∈[0,U-1]);
  3) plot ECDF (overall), survival (hit-only + fit), and hazard (memoryless test).

Analysis 2 (patch tail) is kept, but the plot is improved with a zoomed inset.

Usage:
  python analysis.py --model_path /path/to/Meta-Llama-3-8B --out_dir ./analysis_out \
      --layer 0 --name self_attn.q_proj --analysis all

  # Only Analysis 1:
  python analysis.py ... --analysis hittingtime --eps 0.18

  # Only Analysis 2:
  python analysis.py ... --analysis patch --eps_list 0.15 0.08 0.05 --refine_list 64 64 64
"""

import os
import math
import time
import copy
import argparse
from typing import Dict, Any, Tuple, List

import numpy as np
import torch
import matplotlib.pyplot as plt

from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import compression_core as core
import experiments as exp


# ---------------------------
# Utilities
# ---------------------------


def ensure_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)


def seed_all(seed: int):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))


def mkdir(p: str):
    os.makedirs(p, exist_ok=True)


def find_matrix(model, layer: int, name: str) -> torch.Tensor:
    for li, nm, w in core.iter_model_2d_matrices(model):
        if int(li) == int(layer) and str(nm) == str(name):
            return w
    raise KeyError(f"Cannot find matrix layer={layer}, name={name}")


@torch.no_grad()
def prepare_groups(W2d: torch.Tensor, K: int, scale_mode: str, scale_iters: int, scale_eps: float):
    assert W2d.is_cuda and W2d.ndim == 2
    device = W2d.device
    W = W2d.detach().to(torch.float16)
    out_dim, in_dim = W.shape
    orig_N = int(out_dim * in_dim)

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
        raise ValueError(scale_mode)

    V_flat = V.flatten()
    padded_N = int(V_flat.numel())
    if padded_N % K != 0:
        pad = K - (padded_N % K)
        V_flat = torch.cat([V_flat, torch.zeros(pad, device=device, dtype=torch.float16)], dim=0)
        padded_N = int(V_flat.numel())
    G = padded_N // K
    Vg = V_flat.view(G, K).contiguous()

    meta = {
        "out_dim": int(out_dim),
        "in_dim": int(in_dim),
        "orig_N": int(orig_N),
        "padded_N": int(padded_N),
        "G": int(G),
        "K": int(K),
        "row_scale": row_s.half(),
        "col_scale": col_s.half(),
    }
    return Vg, meta


# ---------------------------
# Search primitives for Analysis 1
# ---------------------------


@torch.no_grad()
def search_theta_argmin_dist_chunked(
    Wg: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    x0: torch.Tensor,
    alpha: torch.Tensor,
    U: int,
    B: int,
    group_subchunk: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Argmin over the virtual codebook; returns (besttheta, bestdist)."""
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
        C = core.transport_gaussian(x, mu, sigma)          # [curB,K]
        Cnorm = (C.float() ** 2).sum(dim=1)                # [curB]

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

    return besttheta, bestdist


@torch.no_grad()
def search_theta_firsthit_raw_chunked(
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """First-hit search that returns raw θ and a found mask.

    Returns:
      theta_raw: int64 [G], equals -1 for MISS groups (never hit within ε).
      found: bool [G], True iff a hit exists within ε (within the scanned horizon U).

    This function is intentionally "analysis-friendly": it does NOT fall back
    to argmin indices for MISS groups.
    """
    device = Wg.device
    assert device.type == "cuda"
    G, K = Wg.shape
    eps2 = float(eps * eps)

    theta = torch.full((G,), -1, device=device, dtype=torch.int64)
    notfound = torch.ones(G, device=device, dtype=torch.bool)

    Wnorm_all = (Wg.float() ** 2).sum(dim=1)

    num_blocks = (U + B - 1) // B
    for bi in range(num_blocks):
        s = bi * B
        curB = min(B, U - s)

        x = core.orbit_block(s, curB, x0, alpha)
        C = core.transport_gaussian(x, mu, sigma)          # [curB,K]
        Cnorm = (C.float() ** 2).sum(dim=1)                # [curB]

        idx_nf_all = notfound.nonzero(as_tuple=False).flatten()
        if idx_nf_all.numel() == 0:
            break

        for st in range(0, idx_nf_all.numel(), group_subchunk):
            sub_ids = idx_nf_all[st:st + group_subchunk]
            Wsub = Wg[sub_ids]
            Wnorm = Wnorm_all[sub_ids]

            dot = torch.matmul(Wsub, C.t()).float()
            dist = (Wnorm[:, None] + Cnorm[None, :] - 2.0 * dot)

            hit = dist <= eps2
            any_hit = hit.any(dim=1)
            if any_hit.any():
                chosen = any_hit.nonzero(as_tuple=False).flatten()
                first = hit.int().argmax(dim=1)

                if int(refine_R) > 0:
                    first_c = first[chosen]
                    dist_c = dist[chosen]
                    offs = torch.arange(int(refine_R), device=device, dtype=torch.int64)[None, :]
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

    found = ~notfound
    return theta, found


# ---------------------------
# Distributions + fitting
# ---------------------------


def ecdf(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.sort(x)
    ys = np.arange(1, len(xs) + 1, dtype=np.float64) / float(len(xs))
    return xs, ys


def survival(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.sort(x)
    ys = 1.0 - (np.arange(1, len(xs) + 1, dtype=np.float64) / float(len(xs)))
    return xs, ys


def bits_fixed(U: int) -> int:
    return int(math.ceil(math.log2(int(U))))


def compute_theta_bytes(theta: torch.Tensor, U: int) -> Dict[str, Any]:
    m = bits_fixed(U)
    packed = core.pack_fixed_bits_i32(theta.to(torch.int64), m)
    fixed_bytes = int(packed.numel() * packed.element_size())

    mean_theta = float(theta.float().mean().item())
    k = max(0, min(16, int(round(math.log2(mean_theta + 1.0)))))
    unary_packed, unary_len, rem_packed = core.rice_encode(theta.to(torch.int64), int(k))
    rice_bytes = int(unary_packed.numel() * unary_packed.element_size()) + int(rem_packed.numel() * rem_packed.element_size())
    return {
        "fixed_bytes": fixed_bytes,
        "rice_bytes": rice_bytes,
        "m_fixed": int(m),
        "k_rice": int(k),
        "unary_len": int(unary_len),
    }


def _safe_exp(x: float) -> float:
    # exp underflows for x < ~ -745 in float64
    if x < -745.0:
        return 0.0
    return float(math.exp(x))


def fit_truncated_geometric_mle(theta: np.ndarray, U: int) -> float:
    """MLE for geometric(p) on {0,1,2,...} conditioned on T < U.

    Model:
      P(T=t | T<U) = p (1-p)^t / (1-(1-p)^U),  t=0..U-1

    We maximize log-likelihood via bisection on the derivative.

    Returns:
      p_hat in (0,1).
    """
    t = theta.astype(np.int64)
    n = int(t.size)
    if n <= 0:
        return float("nan")
    s = float(t.sum())

    lo = 1e-12
    hi = 1.0 - 1e-12

    def dL(p: float) -> float:
        q = 1.0 - p
        # Use exp(U log q) for stability
        logq = math.log(max(q, 1e-300))
        qU = _safe_exp(U * logq)
        qUm1 = _safe_exp((U - 1) * logq) if U >= 1 else 1.0

        denom = 1.0 - qU
        if denom <= 0.0:
            denom = 1e-30

        # d/dp log(1-q^U) = U q^{U-1} / (1-q^U)
        term3 = (U * qUm1) / denom
        return (n / p) - (s / (1.0 - p)) - (n * term3)

    # Bisection (dL is positive near 0, negative near 1)
    f_lo = dL(lo)
    f_hi = dL(hi)
    # Rare numeric corner-case fallback
    if not (f_lo > 0.0 and f_hi < 0.0):
        # fallback to untruncated MLE (still reasonable when U >> mean)
        mean_t = float(t.mean())
        p0 = 1.0 / (mean_t + 1.0 + 1e-12)
        return float(min(max(p0, 1e-9), 1.0 - 1e-9))

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = dL(mid)
        if f_mid > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def truncated_geometric_survival(p: float, U: int, tline: np.ndarray) -> np.ndarray:
    """Survival for geometric conditioned on T<U.

    S(t) = P(T >= t | T<U) = (q^t - q^U) / (1 - q^U), for t=0..U
    """
    q = 1.0 - float(p)
    # compute q^t with exp(t log q)
    logq = math.log(max(q, 1e-300))
    qU = _safe_exp(U * logq)
    denom = 1.0 - qU
    if denom <= 0.0:
        denom = 1e-30

    out = np.empty_like(tline, dtype=np.float64)
    for i, t in enumerate(tline.tolist()):
        qt = _safe_exp(float(t) * logq)
        out[i] = (qt - qU) / denom
    out = np.clip(out, 1e-12, 1.0)
    return out


def hazard_from_samples(theta: np.ndarray, max_t: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute empirical hazard h(t)=P(T=t | T>=t) up to max_t."""
    t = theta.astype(np.int64)
    t = t[(t >= 0) & (t <= max_t)]
    if t.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64), np.array([], dtype=np.int64)

    counts = np.bincount(t, minlength=max_t + 1).astype(np.int64)
    surv_counts = counts[::-1].cumsum()[::-1]
    denom = np.maximum(surv_counts, 1)
    hazard = counts.astype(np.float64) / denom.astype(np.float64)
    ts = np.arange(max_t + 1, dtype=np.int64)
    return ts, hazard, surv_counts


def bin_smooth(ts: np.ndarray, ys: np.ndarray, ws: np.ndarray, bin_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted bin-averaging for a noisy curve."""
    if ts.size == 0:
        return ts, ys
    n = int(ts.size)
    nb = (n + bin_size - 1) // bin_size
    xb = np.zeros(nb, dtype=np.float64)
    yb = np.zeros(nb, dtype=np.float64)
    for bi in range(nb):
        s = bi * bin_size
        e = min(n, (bi + 1) * bin_size)
        w = ws[s:e].astype(np.float64)
        if w.sum() <= 0:
            xb[bi] = float(ts[s:e].mean())
            yb[bi] = float(np.nan)
        else:
            xb[bi] = float(np.average(ts[s:e].astype(np.float64), weights=w))
            yb[bi] = float(np.average(ys[s:e].astype(np.float64), weights=w))
    return xb, yb


# ---------------------------
# Plotting
# ---------------------------


def plot_analysis1(out_path: str,
                   U: int,
                   eps: float,
                   theta_firsthit_final: np.ndarray,
                   theta_argmin: np.ndarray,
                   theta_hit: np.ndarray,
                   hit_ratio: float,
                   p_hat: float):
    """3-panel visualization for Analysis 1."""

    fig = plt.figure(figsize=(16.0, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.0], wspace=0.28)

    # (1) ECDF overall
    ax1 = fig.add_subplot(gs[0, 0])
    x_a, y_a = ecdf(theta_argmin + 1)
    x_f, y_f = ecdf(theta_firsthit_final + 1)

    ax1.plot(x_a, y_a, linestyle="--", linewidth=2.0, color="#444444", label="Argmin (≈uniform)")
    ax1.plot(x_f, y_f, linestyle="-", linewidth=2.2, color="#1f77b4", label="First-hit (final)")
    ax1.set_xscale("log", base=2)
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(True, alpha=0.25)
    ax1.set_xlabel(r"Index $(\theta+1)$ (log$_2$)")
    ax1.set_ylabel("CDF")
    ax1.set_title("Analysis 1A: θ ECDF (overall)")
    ax1.legend(loc="lower right", frameon=True)

    # (2) Survival on hit-only + fit (truncated geometric)
    ax2 = fig.add_subplot(gs[0, 1])

    # Empirical survival for hit-only
    xs_h, ys_h = survival(theta_hit.astype(np.int64))
    # Fit curve
    t_max = int(min(U - 1, np.quantile(theta_hit.astype(np.float64), 0.995))) if theta_hit.size > 0 else 0
    tline = np.arange(0, max(1, t_max + 1), dtype=np.int64)
    ys_fit = truncated_geometric_survival(p_hat, U=U, tline=tline) if theta_hit.size > 0 else np.ones_like(tline, dtype=np.float64)

    ax2.semilogy(xs_h, np.maximum(ys_h, 1e-12), linewidth=2.2, color="#1f77b4", label="Hit-only survival")
    ax2.semilogy(tline, ys_fit, linestyle="--", linewidth=2.0, color="#D62728",
                 label=f"Truncated geometric fit (p={p_hat:.2e})")

    # Optional: show mixture effect (overall) lightly
    xs_all, ys_all = survival(theta_firsthit_final.astype(np.int64))
    ax2.semilogy(xs_all, np.maximum(ys_all, 1e-12), linewidth=1.2, color="#1f77b4", alpha=0.25, label="(overall)")

    ax2.grid(True, alpha=0.25)
    ax2.set_xlabel(r"$t$ (theta)")
    # FIXED: Use \geq instead of \ge to avoid mathtext parsing errors
    ax2.set_ylabel(r"$P(\theta \geq t)$ (log scale)")
    ax2.set_title("Analysis 1B: Hit-only Tail + Truncated Geometric Fit")
    ax2.legend(loc="upper right", frameon=True)

    ax2.text(0.02, 0.04,
             f"U={U}, ε={eps:g}\n"
             f"hit_ratio={hit_ratio*100:.2f}%",
             transform=ax2.transAxes,
             fontsize=10,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#999999", alpha=0.9))

    # (3) Hazard (memoryless test)
    ax3 = fig.add_subplot(gs[0, 2])
    if theta_hit.size > 0:
        max_t = int(min(U - 1, np.quantile(theta_hit.astype(np.float64), 0.995)))
        ts, hz, surv_counts = hazard_from_samples(theta_hit, max_t=max_t)

        # keep only where we have enough remaining samples to reduce noise
        keep = surv_counts >= max(256, int(0.001 * theta_hit.size))
        ts_k = ts[keep]
        hz_k = hz[keep]
        w_k = surv_counts[keep]

        # smooth
        xb, yb = bin_smooth(ts_k.astype(np.int64), hz_k.astype(np.float64), w_k.astype(np.int64), bin_size=64)

        if yb.size:
            ax3.plot(xb, yb, linewidth=2.0, color="#1f77b4", label="Empirical hazard (binned)")
            ax3.set_ylim(0.0, max(0.02, float(np.nanmax(yb) * 1.25)))
        else:
            ax3.text(0.05, 0.95, "Too few hits for empirical hazard",
                     transform=ax3.transAxes, va="top")
        ax3.axhline(float(p_hat), linestyle="--", linewidth=2.0, color="#D62728", label="Geometric hazard p")
        ax3.grid(True, alpha=0.25)
        ax3.set_xlabel("t (theta)")
        # FIXED: Use \geq instead of \ge
        ax3.set_ylabel(r"$h(t)=P(T=t\mid T\geq t)$")
        ax3.set_title("Analysis 1C: Hazard ≈ constant ⇒ memoryless")
        ax3.legend(loc="upper right", frameon=True)
    else:
        ax3.axis("off")
        ax3.text(0.5, 0.5, "No hit samples (hit_ratio=0)\nTry increasing ε.",
                 ha="center", va="center", fontsize=12)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_analysis2(out_path: str,
                   maxabs_pre: np.ndarray,
                   maxabs_post: np.ndarray,
                   target_max_abs: float,
                   patched_ratio: float):
    """Tail survival of per-group max abs error before/after patch (semi-log y) with inset zoom."""

    fig = plt.figure(figsize=(8.0, 4.6))
    ax = fig.add_subplot(1, 1, 1)

    xs0, ys0 = survival(maxabs_pre)
    xs1, ys1 = survival(maxabs_post)

    ax.semilogy(xs0, np.maximum(ys0, 1e-12), linewidth=2.2, color="#444444", label="Before patch")
    ax.semilogy(xs1, np.maximum(ys1, 1e-12), linewidth=2.2, color="#1f77b4", label="After patch")

    ax.axvline(float(target_max_abs), linestyle="--", linewidth=1.8, color="#D62728",
               label=f"target max|e|={target_max_abs:g}")

    ax.grid(True, alpha=0.25)
    ax.set_xlabel("Per-group max |error| (W-space)")
    ax.set_ylabel("Survival: fraction of groups exceeding threshold")
    ax.set_title(f"Analysis 2: Patch Fixes the Tail (patched_ratio≈{patched_ratio*100:.2f}%)")
    ax.legend(loc="upper right", frameon=True)

    # Inset zoom near the target threshold
    axins = inset_axes(ax, width="48%", height="48%", loc="upper left", borderpad=1.0)
    axins.semilogy(xs0, np.maximum(ys0, 1e-12), linewidth=1.6, color="#444444")
    axins.semilogy(xs1, np.maximum(ys1, 1e-12), linewidth=1.6, color="#1f77b4")
    axins.axvline(float(target_max_abs), linestyle="--", linewidth=1.4, color="#D62728")

    x_max_zoom = float(max(target_max_abs * 6.0, np.quantile(maxabs_post, 0.999) * 1.2))
    axins.set_xlim(0.0, max(1e-6, x_max_zoom))
    axins.set_ylim(1e-6, 1.0)
    axins.grid(True, alpha=0.2)
    axins.set_title("Zoom near target", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


# ---------------------------
# Main analyses
# ---------------------------


def run_analysis_hittingtime(args, model):
    W2d = find_matrix(model, args.layer, args.name)
    if W2d.device.type != "cuda":
        raise RuntimeError(f"Selected matrix not on CUDA ({W2d.device}); use --device_map cuda.")

    Vg, meta = prepare_groups(W2d, K=args.K, scale_mode=args.scale_mode, scale_iters=args.scale_iters, scale_eps=args.scale_eps)
    G, K = Vg.shape

    seed_all(args.seed)
    mu = Vg.float().mean(dim=0)
    sigma = Vg.float().std(dim=0) + 1e-6
    x0 = torch.rand(K, device=Vg.device, dtype=torch.float32)
    alpha = torch.rand(K, device=Vg.device, dtype=torch.float32)
    alpha = alpha / (alpha.norm() + 1e-12)

    # 1) First-hit raw (hit / miss)
    t0 = time.perf_counter()
    theta_raw, found = search_theta_firsthit_raw_chunked(
        Vg, mu, sigma, x0, alpha,
        U=int(args.U), B=int(args.B),
        eps=float(args.eps), refine_R=int(args.refine_R),
        group_subchunk=int(args.group_subchunk),
    )
    torch.cuda.synchronize()
    t_firsthit = (time.perf_counter() - t0) * 1000.0

    # 2) Argmin + bestdist (for miss fill + sanity)
    t0 = time.perf_counter()
    theta_a, bestdist = search_theta_argmin_dist_chunked(
        Vg, mu, sigma, x0, alpha,
        U=int(args.U), B=int(args.B),
        group_subchunk=int(args.group_subchunk),
    )
    torch.cuda.synchronize()
    t_argmin = (time.perf_counter() - t0) * 1000.0

    # Fill miss with argmin (matches compression_core behavior)
    theta_f_final = torch.where(found, theta_raw, theta_a)

    # hit ratio
    hit_ratio = float(found.float().mean().item())

    # Sanity: hitable ratio via argmin distance
    eps2 = float(args.eps * args.eps)
    hitable_ratio = float((bestdist <= eps2).float().mean().item())

    # Hit-only theta values
    theta_hit = theta_raw[found]

    theta_f_np = theta_f_final.detach().cpu().numpy().astype(np.int64)
    theta_a_np = theta_a.detach().cpu().numpy().astype(np.int64)
    theta_hit_np = theta_hit.detach().cpu().numpy().astype(np.int64)

    # Fit truncated geometric on hit-only
    p_hat = fit_truncated_geometric_mle(theta_hit_np, U=int(args.U)) if theta_hit_np.size > 0 else float("nan")

    out_fig = os.path.join(args.out_dir, "analysis1_hitting_time_v2.png")
    plot_analysis1(
        out_path=out_fig,
        U=int(args.U),
        eps=float(args.eps),
        theta_firsthit_final=theta_f_np,
        theta_argmin=theta_a_np,
        theta_hit=theta_hit_np,
        hit_ratio=hit_ratio,
        p_hat=p_hat,
    )

    # Coding bytes summary
    bytes_f = compute_theta_bytes(theta_f_final, U=int(args.U))
    bytes_a = compute_theta_bytes(theta_a, U=int(args.U))

    out_json = os.path.join(args.out_dir, "analysis1_hitting_time_v2.json")
    with open(out_json, "w", encoding="utf-8") as f:
        import json
        json.dump({
            "matrix": {"layer": int(args.layer), "name": str(args.name), "shape": list(W2d.shape)},
            "K": int(args.K), "U": int(args.U), "B": int(args.B),
            "eps": float(args.eps), "refine_R": int(args.refine_R),
            "timing_ms": {"firsthit": float(t_firsthit), "argmin": float(t_argmin)},
            "hit_stats": {
                "hit_ratio": hit_ratio,
                "hitable_ratio_via_argmin_dist": hitable_ratio,
                "theta_hit_mean": float(theta_hit_np.mean()) if theta_hit_np.size > 0 else None,
                "theta_hit_median": int(np.median(theta_hit_np)) if theta_hit_np.size > 0 else None,
                "theta_miss_mean": float(theta_a_np[theta_raw.detach().cpu().numpy() < 0].mean()) if hit_ratio < 1.0 else None,
            },
            "theta_stats": {
                "firsthit_final_mean": float(theta_f_np.mean()),
                "firsthit_final_median": int(np.median(theta_f_np)),
                "argmin_mean": float(theta_a_np.mean()),
                "argmin_median": int(np.median(theta_a_np)),
            },
            "geometric_fit": {
                "model": "truncated_geometric_on_hit_only",
                "p_hat": float(p_hat) if not np.isnan(p_hat) else None,
            },
            "coding_bytes": {
                "firsthit_final": bytes_f,
                "argmin": bytes_a,
            }
        }, f, ensure_ascii=False, indent=2)

    print("[analysis1] Saved:", out_fig)
    print("[analysis1] Saved:", out_json)
    print(f"[analysis1] hit_ratio={hit_ratio*100:.3f}% | hitable_ratio(via argmin dist)={hitable_ratio*100:.3f}%")
    if theta_hit_np.size > 0:
        print(f"[analysis1] truncated geometric fit: p_hat={p_hat:.3e} (mean≈{theta_hit_np.mean():.1f})")


def run_analysis_patch(args, model):
    W2d = find_matrix(model, args.layer, args.name)
    if W2d.device.type != "cuda":
        raise RuntimeError(f"Selected matrix not on CUDA ({W2d.device}); use --device_map cuda.")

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
    variant = {"search_mode": "firsthit", "transport_kind": "gaussian", "codec_mode": "best"}

    payload = exp.compress_matrix_variant(
        W2d=W2d,
        K=int(cfg["K"]), U=int(cfg["U"]), B=int(cfg["B"]),
        eps_list=list(cfg["eps_list"]), refine_list=list(cfg["refine_list"]),
        seed=int(cfg["seed"]), group_subchunk=int(cfg["group_subchunk"]),
        target_max_abs=float(cfg["target_max_abs"]),
        target_mean_abs=float(cfg["target_mean_abs"]),
        target_rmse=float(cfg["target_rmse"]),
        max_patch_ratio=float(cfg["max_patch_ratio"]),
        scale_mode=str(cfg["scale_mode"]),
        scale_iters=int(cfg["scale_iters"]),
        scale_eps=float(cfg["scale_eps"]),
        search_mode=str(variant["search_mode"]),
        transport_kind=str(variant["transport_kind"]),
        codec_mode=str(variant["codec_mode"]),
    )

    # Decode pre-patch
    payload_nopatch = copy.deepcopy(payload)
    K = int(payload["K"])
    device = W2d.device
    payload_nopatch["patch"] = {
        "out_idx": torch.empty((0,), device=device, dtype=torch.int32),
        "corr": torch.empty((0, K), device=device, dtype=torch.float16),
    }

    W_hat_pre = exp.decode_matrix_variant(payload_nopatch, device=device)
    W_hat_post = exp.decode_matrix_variant(payload, device=device)

    # Build padded group errors in W-space
    orig_N = int(payload["orig_N"])
    padded_N = int(payload["padded_N"])
    G = padded_N // K

    W_flat = W2d.detach().to(torch.float16).flatten()
    if padded_N > orig_N:
        W_flat = torch.cat([W_flat, torch.zeros(padded_N - orig_N, device=device, dtype=torch.float16)], dim=0)
    Wg = W_flat.view(G, K)

    pre_flat = W_hat_pre.detach().to(torch.float16).flatten()
    if padded_N > orig_N:
        pre_flat = torch.cat([pre_flat, torch.zeros(padded_N - orig_N, device=device, dtype=torch.float16)], dim=0)
    pre_g = pre_flat.view(G, K)

    post_flat = W_hat_post.detach().to(torch.float16).flatten()
    if padded_N > orig_N:
        post_flat = torch.cat([post_flat, torch.zeros(padded_N - orig_N, device=device, dtype=torch.float16)], dim=0)
    post_g = post_flat.view(G, K)

    err_pre = (pre_g.float() - Wg.float()).abs()
    err_post = (post_g.float() - Wg.float()).abs()

    maxabs_pre = err_pre.max(dim=1).values.detach().cpu().numpy()
    maxabs_post = err_post.max(dim=1).values.detach().cpu().numpy()

    patched_ratio = float(payload["patch_stats"]["patched_ratio"])

    out_fig = os.path.join(args.out_dir, "analysis2_patch_tail_v2.png")
    plot_analysis2(
        out_path=out_fig,
        maxabs_pre=maxabs_pre,
        maxabs_post=maxabs_post,
        target_max_abs=float(args.target_max_abs),
        patched_ratio=patched_ratio,
    )

    out_json = os.path.join(args.out_dir, "analysis2_patch_tail_v2.json")
    with open(out_json, "w", encoding="utf-8") as f:
        import json
        json.dump({
            "matrix": {"layer": int(args.layer), "name": str(args.name), "shape": list(W2d.shape)},
            "cfg": cfg,
            "patch_stats": payload["patch_stats"],
            "targets_used": payload["targets_used"],
        }, f, ensure_ascii=False, indent=2)

    # A simple programmatic success check
    remain_ok = (
        float(payload["patch_stats"]["remain_max_abs"]) <= float(args.target_max_abs) + 1e-12
        and float(payload["patch_stats"]["remain_mean_abs"]) <= float(args.target_mean_abs) + 1e-12
        and float(payload["patch_stats"]["remain_rmse"]) <= float(args.target_rmse) + 1e-12
    )

    print("[analysis2] Saved:", out_fig)
    print("[analysis2] Saved:", out_json)
    print(f"[analysis2] patched_ratio={patched_ratio*100:.3f}% | targets_satisfied={remain_ok}")


def build_parser():
    p = argparse.ArgumentParser("Mechanism analysis (2 analyses + plots).")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--device_map", type=str, default="cuda", choices=["cuda", "auto"])
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])

    p.add_argument("--analysis", type=str, default="all", choices=["all", "hittingtime", "patch"])
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--name", type=str, default="self_attn.q_proj")

    # Common
    p.add_argument("--seed", type=int, default=3047)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--U", type=int, default=16384)
    p.add_argument("--B", type=int, default=4096)
    p.add_argument("--group_subchunk", type=int, default=8192)

    # Analysis 1
    p.add_argument("--eps", type=float, default=0.18)
    p.add_argument("--refine_R", type=int, default=64)

    # Analysis 2 (multi-stage)
    p.add_argument("--eps_list", type=float, nargs="+", default=[0.15, 0.08, 0.05])
    p.add_argument("--refine_list", type=int, nargs="+", default=[64, 64, 64])

    # Scaling
    p.add_argument("--scale_mode", type=str, default="rowcol", choices=["rowcol", "row", "none"])
    p.add_argument("--scale_iters", type=int, default=1)
    p.add_argument("--scale_eps", type=float, default=1e-6)

    # Patch constraints
    p.add_argument("--target_max_abs", type=float, default=0.004)
    p.add_argument("--target_mean_abs", type=float, default=5e-4)
    p.add_argument("--target_rmse", type=float, default=8e-4)
    p.add_argument("--max_patch_ratio", type=float, default=0.15)

    return p


def main():
    ensure_cuda()
    args = build_parser().parse_args()
    mkdir(args.out_dir)

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    model, _ = core.load_model(args.model_path, torch_dtype=dtype_map[args.dtype], device_map=args.device_map)

    if args.analysis in ("all", "hittingtime"):
        run_analysis_hittingtime(args, model)
    if args.analysis in ("all", "patch"):
        run_analysis_patch(args, model)

    print("[analysis] All done. Outputs in:", args.out_dir)


if __name__ == "__main__":
    main()
