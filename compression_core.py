import os
import json
import math
import time
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# Core Compression Logic (Unchanged)
# ============================================================

class CUDATimer:
    def __init__(self):
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)

    def __enter__(self):
        torch.cuda.synchronize()
        self.start.record()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.end.record()
        torch.cuda.synchronize()
        self.t1 = time.perf_counter()

    @property
    def ms(self):
        return self.start.elapsed_time(self.end)

    @property
    def wall_ms(self):
        return (self.t1 - self.t0) * 1000.0

@torch.no_grad()
def transport_gaussian(x_u01: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    x = x_u01.clamp(1e-6, 1 - 1e-6).float()
    z = math.sqrt(2.0) * torch.erfinv(2.0 * x - 1.0)
    y = mu.float() + sigma.float() * z
    return y.half()

@torch.no_grad()
def orbit_block(t_start: int, B: int, x0: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    t = torch.arange(t_start, t_start + B, device=x0.device, dtype=torch.float32)
    return torch.frac(x0[None, :].float() + t[:, None] * alpha[None, :].float())

@torch.no_grad()
def pack_fixed_bits_i32(indices: torch.Tensor, m: int) -> torch.Tensor:
    assert 1 <= m <= 30
    device = indices.device
    G = indices.numel()
    total_bits = G * m
    num_words = (total_bits + 31) // 32

    i = torch.arange(G, device=device, dtype=torch.int64)
    bitpos = i * m
    word = bitpos // 32
    offset = bitpos % 32

    val = indices.to(torch.int64)
    out = torch.zeros(num_words, device=device, dtype=torch.int64)
    mask32 = (1 << 32) - 1

    contrib1 = (val << offset) & mask32
    out.scatter_add_(0, word, contrib1)

    span = (offset + m) > 32
    if span.any():
        word2 = word[span] + 1
        shift = 32 - offset[span]
        contrib2 = (val[span] >> shift) & mask32
        out.scatter_add_(0, word2, contrib2)

    return out.to(torch.int32)

@torch.no_grad()
def unpack_fixed_bits_i32(packed: torch.Tensor, m: int, G: int) -> torch.Tensor:
    assert 1 <= m <= 30
    device = packed.device
    mask32 = (1 << 32) - 1
    packed64 = packed.to(torch.int64) & mask32

    i = torch.arange(G, device=device, dtype=torch.int64)
    bitpos = i * m
    word = bitpos // 32
    offset = bitpos % 32

    w1 = packed64[word]
    val1 = w1 >> offset

    span = (offset + m) > 32
    mask_m = (1 << m) - 1

    out = torch.empty(G, device=device, dtype=torch.int64)
    out[~span] = val1[~span] & mask_m

    if span.any():
        bits_low = 32 - offset[span]
        low_mask = (1 << bits_low) - 1
        low_part = val1[span] & low_mask

        w2 = packed64[word[span] + 1]
        bits_high = m - bits_low
        high_mask = (1 << bits_high) - 1
        high_part = w2 & high_mask

        out[span] = low_part | (high_part << bits_low)

    return out

@torch.no_grad()
def pack_bool_to_i32(bits: torch.Tensor) -> torch.Tensor:
    device = bits.device
    L = bits.numel()
    num_words = (L + 31) // 32
    out = torch.zeros(num_words, device=device, dtype=torch.int64)

    i = torch.arange(L, device=device, dtype=torch.int64)
    word = i // 32
    offset = i % 32
    val = bits.to(torch.int64) << offset
    out.scatter_add_(0, word, val)
    return out.to(torch.int32)

@torch.no_grad()
def unpack_i32_to_bool(packed: torch.Tensor, L: int) -> torch.Tensor:
    device = packed.device
    mask32 = (1 << 32) - 1
    packed64 = packed.to(torch.int64) & mask32

    i = torch.arange(L, device=device, dtype=torch.int64)
    word = i // 32
    offset = i % 32
    w = packed64[word]
    bit = (w >> offset) & 1
    return bit.bool()

@torch.no_grad()
def rice_encode(theta: torch.Tensor, k: int):
    assert 0 <= k <= 20
    device = theta.device
    G = theta.numel()
    M = 1 << k

    q = (theta // M).to(torch.int64)
    r = (theta % M).to(torch.int64)

    lengths = q + 1
    offsets = torch.cumsum(lengths, 0) - lengths
    unary_len = int((offsets[-1] + lengths[-1]).item())

    pos = torch.arange(unary_len, device=device, dtype=torch.int64)
    boundaries = offsets[1:]
    sym = torch.bucketize(pos, boundaries, right=True)
    within = pos - offsets[sym]

    unary_bits = within < q[sym]
    unary_packed = pack_bool_to_i32(unary_bits)

    rem_packed = pack_fixed_bits_i32(r, k) if k > 0 else torch.empty(0, device=device, dtype=torch.int32)
    return unary_packed, unary_len, rem_packed

@torch.no_grad()
def rice_decode(unary_packed: torch.Tensor, unary_len: int, rem_packed: torch.Tensor, k: int, G: int):
    device = unary_packed.device
    unary_bits = unpack_i32_to_bool(unary_packed, unary_len)
    zero_pos = (~unary_bits).nonzero(as_tuple=False).flatten()
    if zero_pos.numel() != G:
        zero_pos = zero_pos[:G]

    prev = torch.cat([torch.tensor([-1], device=device, dtype=torch.int64), zero_pos[:-1]])
    q = (zero_pos - prev) - 1
    r = unpack_fixed_bits_i32(rem_packed, k, G) if k > 0 else torch.zeros(G, device=device, dtype=torch.int64)
    return q * (1 << k) + r

@torch.no_grad()
def search_theta_firsthit_chunked(
    Wg: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, x0: torch.Tensor, alpha: torch.Tensor,
    U: int, B: int, eps: float, refine_R: int, group_subchunk: int = 8192
):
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

        x = orbit_block(s, curB, x0, alpha)
        C = transport_gaussian(x, mu, sigma)                 # [curB,K]
        Cnorm = (C.float() ** 2).sum(dim=1)                  # [curB]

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
def code_from_theta(theta, mu, sigma, x0, alpha):
    x = torch.frac(x0[None, :].float() + theta[:, None].float() * alpha[None, :].float())
    return transport_gaussian(x, mu, sigma)  # fp16

@torch.no_grad()
def encode_theta_best(theta: torch.Tensor, U: int):
    """
    Return:
      enc: dict with fields:
        {"codec":"rice", "k":..., "unary_len":..., "unary_packed":..., "rem_packed":...}
        or {"codec":"fixed", "m":..., "packed":...}
      bytes_est: estimated tensor payload bytes of enc
    """
    device = theta.device
    G = theta.numel()

    # fixed
    m_fixed = int(math.ceil(math.log2(U)))
    fixed_packed = pack_fixed_bits_i32(theta, m_fixed)
    fixed_bytes = int(fixed_packed.numel() * fixed_packed.element_size())

    # rice
    mean_theta = float(theta.float().mean().item())
    k_rice = max(0, min(16, int(round(math.log2(mean_theta + 1.0)))))
    unary_packed, unary_len, rem_packed = rice_encode(theta, k_rice)
    rice_bytes = int(unary_packed.numel() * unary_packed.element_size()) + int(rem_packed.numel() * rem_packed.element_size())

    if rice_bytes <= fixed_bytes:
        enc = {
            "codec": "rice",
            "k": int(k_rice),
            "unary_len": int(unary_len),
            "unary_packed": unary_packed,
            "rem_packed": rem_packed,
        }
        return enc, rice_bytes
    else:
        enc = {
            "codec": "fixed",
            "m": int(m_fixed),
            "packed": fixed_packed,
        }
        return enc, fixed_bytes


@torch.no_grad()
def decode_theta_best(encoded: dict, U: int, G: int, device: torch.device):
    codec = encoded["codec"]
    if codec == "rice":
        k = int(encoded["k"])
        unary_len = int(encoded["unary_len"])
        return rice_decode(
            encoded["unary_packed"].to(device),
            unary_len,
            encoded["rem_packed"].to(device),
            k, G
        )
    elif codec == "fixed":
        m = int(encoded["m"])
        return unpack_fixed_bits_i32(encoded["packed"].to(device), m, G)
    else:
        raise ValueError(f"Unknown codec: {codec}")


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        t = [_to_cpu(x) for x in obj]
        return type(obj)(t)
    return obj

@torch.no_grad()
def compute_rowcol_scales(W: torch.Tensor, iters: int = 1, eps: float = 1e-6):
    """
    W: fp16 on CUDA
    Return: row_scale [out], col_scale [in] in fp16
    """
    X = W.float()
    out_dim, in_dim = X.shape
    row_scale = torch.ones(out_dim, device=W.device, dtype=torch.float32)
    col_scale = torch.ones(in_dim, device=W.device, dtype=torch.float32)

    for _ in range(iters):
        rs = torch.sqrt((X * X).mean(dim=1) + eps * eps)   # [out]
        X = X / rs[:, None]
        row_scale = row_scale * rs

        cs = torch.sqrt((X * X).mean(dim=0) + eps * eps)   # [in]
        X = X / cs[None, :]
        col_scale = col_scale * cs

    return row_scale.half(), col_scale.half()

@torch.no_grad()
def choose_patch_groups_capped(
    err_gk: torch.Tensor,        # [G,K] float32 in ORIGINAL space
    target_max_abs: float,
    target_mean_abs: float,
    target_rmse: float,
    max_patch_ratio: float,
    relax_factor: float = 1.5,
    max_relax_iters: int = 12,
):
    """
    Returns:
      selected [G] bool
      final_targets dict
      stats dict
    Strategy:
      - try satisfy targets, but if selected too many groups -> relax targets multiplicatively.
      - if still too many, cap by selecting highest per_max among selected to fit budget.
    """
    abs_err = err_gk.abs()
    per_max = abs_err.max(dim=1).values                  # [G]
    per_sumabs = abs_err.sum(dim=1)                      # [G]
    per_sumsq = (err_gk * err_gk).sum(dim=1)             # [G]

    G, K = err_gk.shape
    denom = float(G * K)
    budget = int(max(0, min(G, int(max_patch_ratio * G))))

    tmax = float(target_max_abs)
    tmean = float(target_mean_abs)
    trmse = float(target_rmse)

    def select_with_targets(_tmax, _tmean, _trmse):
        selected = per_max > _tmax

        # mean constraint
        if _tmean > 0:
            total_sumabs = float(per_sumabs.sum().item())
            removed_sumabs = float(per_sumabs[selected].sum().item()) if selected.any() else 0.0
            remaining_sumabs = total_sumabs - removed_sumabs
            need_remove = remaining_sumabs - _tmean * denom
            if need_remove > 0:
                # pick more groups by largest per_sumabs
                mask = ~selected
                scores = per_sumabs.clone()
                scores[~mask] = -1.0
                k = min(int(mask.sum().item()), budget - int(selected.sum().item()))
                if k > 0:
                    topv, topi = torch.topk(scores, k=k, largest=True)
                    # heuristic: keep those with positive scores
                    add = topv > 0
                    selected[topi[add]] = True

        # rmse constraint
        if _trmse > 0:
            total_sumsq = float(per_sumsq.sum().item())
            removed_sumsq = float(per_sumsq[selected].sum().item()) if selected.any() else 0.0
            remaining_sumsq = total_sumsq - removed_sumsq
            target_total = (_trmse * _trmse) * denom
            need_remove_sq = remaining_sumsq - target_total
            if need_remove_sq > 0:
                mask = ~selected
                scores = per_sumsq.clone()
                scores[~mask] = -1.0
                k = min(int(mask.sum().item()), budget - int(selected.sum().item()))
                if k > 0:
                    topv, topi = torch.topk(scores, k=k, largest=True)
                    add = topv > 0
                    selected[topi[add]] = True

        return selected

    selected = select_with_targets(tmax, tmean, trmse)
    sel_cnt = int(selected.sum().item())

    relax_steps = 0
    while sel_cnt > budget and relax_steps < max_relax_iters:
        tmax *= relax_factor
        tmean *= relax_factor
        trmse *= relax_factor
        selected = select_with_targets(tmax, tmean, trmse)
        sel_cnt = int(selected.sum().item())
        relax_steps += 1

    # final hard cap if still over budget
    if sel_cnt > budget and budget > 0:
        idx = selected.nonzero(as_tuple=False).flatten()
        scores = per_max[idx]  # prioritize max violation
        k = min(budget, idx.numel())
        top = torch.topk(scores, k=k, largest=True).indices
        keep_idx = idx[top]
        selected2 = torch.zeros_like(selected)
        selected2[keep_idx] = True
        selected = selected2
        sel_cnt = int(selected.sum().item())

    # measure remaining (unpatched) error stats
    rem = ~selected
    if rem.any():
        rem_err = err_gk[rem]
        max_abs = float(rem_err.abs().max().item())
        mean_abs = float(rem_err.abs().mean().item())
        rmse = float(torch.sqrt((rem_err * rem_err).mean()).item())
    else:
        max_abs, mean_abs, rmse = 0.0, 0.0, 0.0

    return selected, {"tmax": tmax, "tmean": tmean, "trmse": trmse}, {
        "budget_groups": int(budget),
        "patched_groups": int(sel_cnt),
        "patched_ratio": float(sel_cnt / max(1, G)),
        "remain_max_abs": max_abs,
        "remain_mean_abs": mean_abs,
        "remain_rmse": rmse,
        "relax_steps": int(relax_steps),
    }


@torch.no_grad()
def compress_matrix(
    W2d: torch.Tensor,
    K: int, U: int, B: int,
    eps_list, refine_list,
    seed: int, group_subchunk: int,
    # targets + patch cap
    target_max_abs: float,
    target_mean_abs: float,
    target_rmse: float,
    max_patch_ratio: float,
    # scaling
    scale_mode: str,          # "rowcol" or "row" or "none"
    scale_iters: int,
    scale_eps: float,
):
    assert W2d.is_cuda and W2d.ndim == 2
    device = W2d.device
    torch.manual_seed(seed)

    W = W2d.detach().to(torch.float16)
    out_dim, in_dim = W.shape
    orig_N = out_dim * in_dim

    # scaling
    if scale_mode == "rowcol":
        row_s, col_s = compute_rowcol_scales(W, iters=scale_iters, eps=scale_eps)
        V = (W.float() / row_s[:, None].float() / col_s[None, :].float()).half()
    elif scale_mode == "row":
        row_s = torch.sqrt((W.float() * W.float()).mean(dim=1) + (scale_eps ** 2)).half()
        col_s = torch.ones(in_dim, device=device, dtype=torch.float16)
        V = (W.float() / row_s[:, None].float()).half()
    else:
        row_s = torch.ones(out_dim, device=device, dtype=torch.float16)
        col_s = torch.ones(in_dim, device=device, dtype=torch.float16)
        V = W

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

    # N-stage residual coding on Vg
    stages = []
    Rg = Vg
    Csum = torch.zeros_like(Vg, dtype=torch.float32)

    for si, (eps, refine_R) in enumerate(zip(eps_list, refine_list)):
        mu = Rg.float().mean(dim=0)
        sigma = Rg.float().std(dim=0) + 1e-6
        x0 = torch.rand(K, device=device, dtype=torch.float32)
        alpha = torch.rand(K, device=device, dtype=torch.float32)
        alpha = alpha / (alpha.norm() + 1e-12)

        theta = search_theta_firsthit_chunked(
            Rg, mu, sigma, x0, alpha,
            U=U, B=B, eps=float(eps), refine_R=int(refine_R), group_subchunk=group_subchunk
        )
        C = code_from_theta(theta, mu, sigma, x0, alpha).float()  # [G,K]
        Csum = Csum + C
        Rg = (Rg.float() - C).half()

        enc, enc_bytes = encode_theta_best(theta, U)

        stages.append({
            "mu": mu.half(), "sigma": sigma.half(),
            "x0": x0, "alpha": alpha,
            "encoded": enc,
            "encoded_bytes_est": int(enc_bytes),
            "eps": float(eps),
            "refine_R": int(refine_R),
        })

    # reconstruct V -> W_hat in original space
    Vg_hat = Csum.half()
    V_flat_hat = Vg_hat.reshape(-1)[:orig_N].view(out_dim, in_dim).contiguous()
    W_hat = (V_flat_hat.float() * row_s[:, None].float() * col_s[None, :].float()).half()

    W_hat_flat = W_hat.flatten()
    if padded_N > orig_N:
        W_hat_flat = torch.cat([W_hat_flat, torch.zeros(padded_N - orig_N, device=device, dtype=torch.float16)], dim=0)
    Wg_hat = W_hat_flat.view(G, K)

    err = (Wg_hat.float() - Wg.float())  # [G,K] float32

    selected, final_targets, patch_stats = choose_patch_groups_capped(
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
        "shape": [out_dim, in_dim],
        "K": int(K), "U": int(U), "B": int(B),
        "orig_N": int(orig_N), "padded_N": int(padded_N),
        "scale_mode": scale_mode,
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
    }
    return payload


@torch.no_grad()
def decode_matrix(payload: dict, device: torch.device):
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
        theta = decode_theta_best(st["encoded"], U=U, G=G, device=device)
        C = code_from_theta(theta, mu, sigma, x0, alpha).float()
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
# Helpers
# ============================================================
def load_model(model_path, torch_dtype=torch.float16, device_map="cuda"):
    print(f"\nLoading model from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, use_fast=False, padding_side="left", trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    ).eval()
    print(f"Model loaded successfully! Type: {model.config.model_type}")
    return model, tokenizer

def iter_model_2d_matrices(model):
    """
    Iterates over 2D linear layer weights for Llama-2/3 and OPT-6.7b models.
    """
    model_type = getattr(model.config, "model_type", "llama").lower()
    
    if "llama" in model_type:
        # Works for Llama 2 and Llama 3
        layers = model.model.layers
        for i, layer in enumerate(layers):
            yield (i, "self_attn.q_proj", layer.self_attn.q_proj.weight)
            yield (i, "self_attn.k_proj", layer.self_attn.k_proj.weight)
            yield (i, "self_attn.v_proj", layer.self_attn.v_proj.weight)
            yield (i, "self_attn.o_proj", layer.self_attn.o_proj.weight)
            yield (i, "mlp.gate_proj", layer.mlp.gate_proj.weight)
            yield (i, "mlp.up_proj", layer.mlp.up_proj.weight)
            yield (i, "mlp.down_proj", layer.mlp.down_proj.weight)
            
    elif "opt" in model_type:
        # Works for OPT 6.7B and similar
        # OPT usually stores layers in model.model.decoder.layers
        layers = model.model.decoder.layers
        for i, layer in enumerate(layers):
            yield (i, "self_attn.k_proj", layer.self_attn.k_proj.weight)
            yield (i, "self_attn.v_proj", layer.self_attn.v_proj.weight)
            yield (i, "self_attn.q_proj", layer.self_attn.q_proj.weight)
            yield (i, "self_attn.out_proj", layer.self_attn.out_proj.weight)
            yield (i, "fc1", layer.fc1.weight)
            yield (i, "fc2", layer.fc2.weight)
            
    else:
        print(f"Warning: Model type '{model_type}' not explicitly supported by iterator. Trying generic Llama-like iteration.")
        # Fallback to Llama structure or return empty if unsafe
        if hasattr(model, "model") and hasattr(model.model, "layers"):
             layers = model.model.layers
             for i, layer in enumerate(layers):
                if hasattr(layer, "self_attn"):
                     if hasattr(layer.self_attn, "q_proj"): yield (i, "self_attn.q_proj", layer.self_attn.q_proj.weight)
                     if hasattr(layer.self_attn, "k_proj"): yield (i, "self_attn.k_proj", layer.self_attn.k_proj.weight)
                     if hasattr(layer.self_attn, "v_proj"): yield (i, "self_attn.v_proj", layer.self_attn.v_proj.weight)
                     if hasattr(layer.self_attn, "o_proj"): yield (i, "self_attn.o_proj", layer.self_attn.o_proj.weight)
                if hasattr(layer, "mlp"):
                     if hasattr(layer.mlp, "gate_proj"): yield (i, "mlp.gate_proj", layer.mlp.gate_proj.weight)
                     if hasattr(layer.mlp, "up_proj"): yield (i, "mlp.up_proj", layer.mlp.up_proj.weight)
                     if hasattr(layer.mlp, "down_proj"): yield (i, "mlp.down_proj", layer.mlp.down_proj.weight)


def compression_report(after_dir: str):
    manifest_path = os.path.join(after_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        print(f"[Report] missing manifest: {manifest_path}")
        return

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    entries = manifest["entries"]

    orig_elems = 0
    for e in entries:
        r, c = e["shape"]
        orig_elems += int(r) * int(c)
    orig_bytes = orig_elems * 2

    disk_bytes = os.path.getsize(manifest_path)
    payload_bytes = 0
    theta_bytes = 0
    patch_bytes = 0
    scale_bytes = 0
    stats_bytes = 0

    def tensor_bytes(obj):
        if torch.is_tensor(obj):
            return obj.numel() * obj.element_size()
        if isinstance(obj, dict):
            return sum(tensor_bytes(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(tensor_bytes(v) for v in obj)
        return 0

    for e in entries:
        fp = os.path.join(after_dir, e["file"])
        disk_bytes += os.path.getsize(fp)
        p = torch.load(fp, map_location="cpu")

        payload_bytes += tensor_bytes(p)
        scale_bytes += tensor_bytes(p.get("row_scale", None)) + tensor_bytes(p.get("col_scale", None))
        patch_bytes += tensor_bytes(p.get("patch", {}))

        # theta streams live in stages[].encoded
        st = p.get("stages", [])
        for s in st:
            theta_bytes += tensor_bytes(s.get("encoded", {}))
            stats_bytes += tensor_bytes({k: s.get(k) for k in ["mu","sigma","x0","alpha"] if k in s})

    def fmt(n):
        return f"{n/1024/1024:.2f} MiB"

    print("\n================ Compression Report ================")
    print(f"After dir               : {after_dir}")
    print(f"Matrices counted        : {len(entries)}")
    print(f"Original FP16 bytes     : {orig_bytes}  ({fmt(orig_bytes)})")
    print("\n[Disk footprint]")
    print(f"Saved bytes on disk     : {disk_bytes}  ({fmt(disk_bytes)})")
    print(f"Disk compression ratio  : {disk_bytes/orig_bytes:.4f}")
    print("\n[Algorithmic payload]")
    print(f"Sum(tensor bytes)       : {payload_bytes}  ({fmt(payload_bytes)})")
    print(f"Payload ratio           : {payload_bytes/orig_bytes:.4f}")
    print("\n[Payload breakdown (approx)]")
    print(f"  theta streams bytes   : {theta_bytes}  ({fmt(theta_bytes)})")
    print(f"  patch bytes           : {patch_bytes}  ({fmt(patch_bytes)})")
    print(f"  scales bytes          : {scale_bytes}  ({fmt(scale_bytes)})")
    print(f"  stats+orbit bytes     : {stats_bytes}  ({fmt(stats_bytes)})")
    print("====================================================\n")

@torch.no_grad()
def compress_all_and_save(model, after_dir, cfg, allow_overwrite=False):
    os.makedirs(after_dir, exist_ok=True)
    
    # Dynamically select iterator based on model type
    mats = list(iter_model_2d_matrices(model))
    
    print(f"\nFound {len(mats)} 2D matrices. Start compression to: {after_dir}")

    entries = []
    total_ms = 0.0

    for idx, (layer_i, name, w) in enumerate(mats):
        if w.device.type != "cuda":
            raise RuntimeError(f"{layer_i}/{name} weight not on CUDA: {w.device}")

        save_name = f"layer{layer_i:02d}__{name.replace('.', '_')}.pt"
        save_path = os.path.join(after_dir, save_name)
        if os.path.exists(save_path) and (not allow_overwrite):
            entries.append({"layer": layer_i, "name": name, "file": save_name, "shape": list(w.shape)})
            continue

        with CUDATimer() as t:
            payload = compress_matrix(
                W2d=w,
                K=cfg["K"], U=cfg["U"], B=cfg["B"],
                eps_list=cfg["eps_list"],
                refine_list=cfg["refine_list"],
                seed=cfg["seed"] + idx,
                group_subchunk=cfg["group_subchunk"],
                target_max_abs=cfg["target_max_abs"],
                target_mean_abs=cfg["target_mean_abs"],
                target_rmse=cfg["target_rmse"],
                max_patch_ratio=cfg["max_patch_ratio"],
                scale_mode=cfg["scale_mode"],
                scale_iters=cfg["scale_iters"],
                scale_eps=cfg["scale_eps"],
            )
        total_ms += t.ms

        payload_cpu = _to_cpu(payload)
        payload_cpu["layer"] = layer_i
        payload_cpu["name"] = name
        torch.save(payload_cpu, save_path)

        ps = payload_cpu["patch_stats"]
        entries.append({
            "layer": layer_i, "name": name, "file": save_name, "shape": list(w.shape),
            "patched_ratio": ps["patched_ratio"],
            "patched_groups": ps["patched_groups"],
            "budget_groups": ps["budget_groups"],
            "relax_steps": ps["relax_steps"],
            "remain_max_abs": ps["remain_max_abs"],
            "remain_mean_abs": ps["remain_mean_abs"],
            "remain_rmse": ps["remain_rmse"],
            "targets_used": payload_cpu["targets_used"],
        })

        if (idx + 1) % 10 == 0:
            print(f"[{idx+1}/{len(mats)}] avg GPU compress {(total_ms/(idx+1)):.2f} ms/matrix | last patched_ratio={ps['patched_ratio']:.4f}")

    manifest = {
        "model_type": getattr(model.config, "model_type", "unknown"),
        "count": len(entries), 
        "entries": entries, 
        "cfg": cfg
    }
    manifest_path = os.path.join(after_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\nSaved compressed matrices to: {after_dir}")
    print(f"Manifest: {manifest_path}")
    compression_report(after_dir)

@torch.no_grad()
def decode_all_from_dir_and_load(model, after_dir):
    manifest_path = os.path.join(after_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"manifest.json not found in {after_dir}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    mp = {(e["layer"], e["name"]): e["file"] for e in manifest["entries"]}

    # Check model type consistency if possible
    saved_type = manifest.get("model_type", "unknown")
    current_type = getattr(model.config, "model_type", "unknown")
    if saved_type != "unknown" and saved_type != current_type:
        print(f"[Warning] Manifest model type '{saved_type}' differs from loaded model '{current_type}'")

    mats = list(iter_model_2d_matrices(model))
    print(f"\nDecoding {len(mats)} matrices from {after_dir} and loading into model...")

    total_ms = 0.0
    for idx, (layer_i, name, w) in enumerate(mats):
        key = (layer_i, name)
        if key not in mp:
            print(f"Warning: layer {layer_i} {name} not found in manifest, skipping.")
            continue
            
        file_path = os.path.join(after_dir, mp[key])
        payload = torch.load(file_path, map_location="cpu")

        if w.device.type != "cuda":
            raise RuntimeError(f"{layer_i}/{name} target not on CUDA: {w.device}")

        with CUDATimer() as t:
            W_hat = decode_matrix(payload, device=w.device)
            w.copy_(W_hat.to(dtype=w.dtype))
        total_ms += t.ms

        if (idx + 1) % 20 == 0:
            print(f"[{idx+1}/{len(mats)}] avg GPU decode {(total_ms/(idx+1)):.2f} ms/matrix")

    print("\nAll matrices decoded and loaded into model.")