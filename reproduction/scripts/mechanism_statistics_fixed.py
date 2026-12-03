#!/usr/bin/env python3
"""Corrected CPU statistics for truncated hit-time histograms.

Uses the full hit-only histogram on [0, U). The conditional geometric hazard
is not constant, and truncating a plot must not remove tail observations from
its risk sets. These are derived statistics, not additional GPU experiments.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

def truncated_mean_from_x(x: float, U: int) -> float:
    """E[T | T<U] for lambda=-log(1-p), x=lambda*U; stable at x=0."""
    if x == 0:
        return (U - 1) / 2.0
    if x < 0:
        raise ValueError("x must be nonnegative")
    if x < 0.01:
        # Bernoulli expansion avoids subtracting two terms of order 1/lambda.
        invU = 1.0 / U
        return ((U - 1) / 2.0
                - (U - invU) * x / 12.0
                + (U - invU**3) * x**3 / 720.0
                - (U - invU**5) * x**5 / 30240.0)
    lam = x / U
    first = 0.0 if lam > 700 else 1.0 / math.expm1(lam)
    second = 0.0 if x > 700 else U / math.expm1(x)
    return first - second

def fit_truncated_geometric_from_mean(mean: float, U: int) -> dict:
    if U < 1 or not math.isfinite(mean) or mean < 0 or mean > U - 1:
        raise ValueError("Invalid U or mean")
    if U == 1:
        return {"p": None, "lambda_times_U": 0.0,
                "boundary": "not_identifiable_U1", "model_mean": 0.0}
    if mean == 0:
        return {"p": 1.0, "lambda_times_U": None,
                "boundary": "point_mass_zero", "model_mean": 0.0}
    if mean >= (U - 1) / 2.0:
        return {"p": 0.0, "lambda_times_U": 0.0,
                "boundary": "uniform_p_to_zero",
                "model_mean": (U - 1) / 2.0}
    hi = 1.0
    while truncated_mean_from_x(hi, U) > mean:
        hi *= 2.0
    x = brentq(lambda value: truncated_mean_from_x(value, U) - mean,
               0.0, hi, xtol=1e-14, rtol=1e-14)
    p = -math.expm1(-x / U)
    return {"p": p, "lambda_times_U": x, "boundary": None,
            "model_mean": truncated_mean_from_x(x, U)}

def conditional_geometric_curves(fit: dict, U: int):
    t = np.arange(U, dtype=np.float64)
    p = fit["p"]
    if p is None or p == 0:
        pmf = np.full(U, 1.0 / U)
        cdf = (t + 1) / U
        hazard = 1.0 / (U - t)
    elif p == 1:
        pmf = np.zeros(U); pmf[0] = 1.0
        cdf = np.ones(U)
        hazard = np.full(U, np.nan); hazard[0] = 1.0
    else:
        lam = fit["lambda_times_U"] / U
        denom = -math.expm1(-lam * U)
        pmf = p * np.exp(-lam * t) / denom
        cdf = -np.expm1(-lam * (t + 1)) / denom
        hazard = p / (-np.expm1(-lam * (U - t)))
    return pmf, cdf, hazard

def audit_histogram(histogram, include_curves=False):
    a = np.asarray(histogram)
    if a.ndim != 1 or len(a) < 1 or not np.issubdtype(a.dtype, np.number):
        raise ValueError("Histogram must be a nonempty numeric vector")
    if not np.all(np.isfinite(a)) or np.any(a < 0) or np.any(a != np.floor(a)):
        raise ValueError("Histogram counts must be nonnegative integers")
    h = a.astype(np.int64)
    U = len(h)
    count = sum(int(v) for v in h)
    if count < 1:
        raise ValueError("Histogram has no hits")
    weighted_sum = sum(i * int(v) for i, v in enumerate(h))
    mean = weighted_sum / count
    fit = fit_truncated_geometric_from_mean(mean, U)
    pmf, model_cdf, model_hazard = conditional_geometric_curves(fit, U)
    cumulative = np.cumsum(h, dtype=np.int64)
    risk = np.cumsum(h[::-1], dtype=np.int64)[::-1]
    empirical_hazard = np.divide(h, risk, where=risk > 0,
                                out=np.full(U, np.nan, dtype=np.float64))
    empirical_cdf = cumulative / count
    empirical_pmf = h / count
    lower = int(np.searchsorted(cumulative, (count + 1) // 2, side="left"))
    upper = int(np.searchsorted(cumulative, (count + 2) // 2, side="left"))
    support = np.flatnonzero(h)
    positive = empirical_pmf > 0
    entropy = float(-np.sum(empirical_pmf[positive] * np.log2(empirical_pmf[positive])))
    result = {
        "source": "CPU-derived statistics from supplied full GPU hit-only histogram",
        "U": U, "hit_count": count, "exact_integer_theta_sum": weighted_sum,
        "theta_mean": mean, "theta_median_lower": lower,
        "theta_median_midpoint": (lower + upper) / 2.0,
        "theta_max": int(support[-1]),
        "fixed_bits_for_full_search_horizon": int(math.ceil(math.log2(U))) if U > 1 else 0,
        "fit": fit,
        "untruncated_mean_based_p_for_comparison": 1.0 / (mean + 1.0),
        "cdf_max_absolute_difference": float(np.max(np.abs(empirical_cdf - model_cdf))),
        "cdf_max_difference_location": int(np.argmax(np.abs(empirical_cdf - model_cdf))),
        "hit_only_empirical_entropy_bits": entropy,
        "notes": [
            "The geometric model is conditioned on T<U; its hazard rises toward the horizon.",
            "All tail observations remain in the empirical risk sets.",
            "No iid p-value is reported for correlated groups from one deterministic weight matrix.",
            "Hit-only entropy is not total-model bits/weight and omits miss/fallback indices and metadata."
        ],
    }
    if include_curves:
        result["histogram"] = h.tolist()
        result["empirical_cdf"] = empirical_cdf.tolist()
        result["model_cdf"] = model_cdf.tolist()
        result["risk_set"] = risk.tolist()
        result["empirical_hazard"] = [None if not math.isfinite(v) else float(v)
                                       for v in empirical_hazard]
        result["conditional_model_hazard"] = [None if not math.isfinite(v) else float(v)
                                               for v in model_hazard]
    return result

def self_check():
    cases = {"exact_geometric_p_half": [8,4,2,1],
             "uniform": [1,1,1,1], "all_zero_indices": [3,0,0,0],
             "increasing_distribution_boundary": [1,2,4,8]}
    results = {k:audit_histogram(v, True) for k,v in cases.items()}
    assert abs(results["exact_geometric_p_half"]["fit"]["p"] - .5) < 1e-12
    assert results["uniform"]["fit"]["p"] == 0
    assert results["all_zero_indices"]["fit"]["p"] == 1
    assert results["increasing_distribution_boundary"]["fit"]["p"] == 0
    assert results["uniform"]["risk_set"] == [4,3,2,1]
    checks = {str(m):fit_truncated_geometric_from_mean(m,16384) for m in [1000,4000,8000]}
    return {"status":"completed", "mathematical_test_cases":results,
            "U16384_mean_reference_checks":checks}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input")
    parser.add_argument("--hist_key")
    parser.add_argument("--output",required=True)
    parser.add_argument("--include_curves",action="store_true")
    parser.add_argument("--self_check",action="store_true")
    args=parser.parse_args()
    if args.self_check:
        result=self_check()
    else:
        if not args.input or not args.hist_key:
            parser.error("--input and --hist_key are required")
        data=Path(args.input).read_bytes()
        obj=json.loads(data)
        for part in args.hist_key.split("."):
            obj=obj[int(part)] if isinstance(obj,list) else obj[part]
        result=audit_histogram(obj,args.include_curves)
        result["source_result_path"]=str(Path(args.input).resolve())
        result["source_result_sha256"]=hashlib.sha256(data).hexdigest()
        result["source_histogram_key"]=args.hist_key
    result["statistics_script_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    target=Path(args.output)
    with target.open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k not in
                     ("mathematical_test_cases","histogram","empirical_cdf",
                      "model_cdf","risk_set","empirical_hazard","conditional_model_hazard")},
                     ensure_ascii=False,indent=2,allow_nan=False),flush=True)

if __name__=="__main__":
    main()
