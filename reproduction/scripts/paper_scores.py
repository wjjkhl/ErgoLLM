#!/usr/bin/env python3
"""Compute the seven-task mean used in Table 1 of the paper from raw eval JSON.

Run with one or more evaluation reports for a single configuration.
Reports may be combined for classification or separate for each task.
Requires full test sets; use --allow-subset only for exploratory checks.
This script uses bleu_acc, not normalized BLEU or MC2, and GSM8K strict-match
with five-shot prompting. No published scores are embedded.
"""
import argparse
import json
import math
from pathlib import Path

TASKS = {
    "openbookqa": ("acc,none", 0, 500),
    "arc_easy": ("acc,none", 0, 2376),
    "winogrande": ("acc,none", 0, 1267),
    "hellaswag": ("acc,none", 0, 10042),
    "piqa": ("acc,none", 0, 1838),
    "truthfulqa_gen": ("bleu_acc,none", 0, 817),
    "gsm8k": ("exact_match,strict-match", 5, 1319),
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--allow-subset", action="store_true")
    args = p.parse_args()
    scores = {}
    for path in args.reports:
        d = json.loads(path.read_text())
        for task, (metric, shots, expected_n) in TASKS.items():
            result = d.get("results", {}).get(task)
            if result is None:
                continue
            if task in scores:
                raise ValueError(f"Duplicate task {task} in {path}")
            protocol = d.get("protocol", {})
            if protocol.get("num_fewshot") != shots:
                raise ValueError(f"Incorrect few-shot protocol for {task}: {path}")
            n = d.get("n-samples", {}).get(task, {}).get("effective")
            if not args.allow_subset and n != expected_n:
                raise ValueError(f"Unexpected test-set size for {task}: {n}")
            v = float(result[metric])
            if not math.isfinite(v) or not 0 <= v <= 1:
                raise ValueError(f"Invalid score for {task}")
            scores[task] = v
    missing = set(TASKS) - set(scores)
    if missing:
        raise ValueError(f"Missing tasks: {sorted(missing)}")
    ordered = {task: scores[task] for task in TASKS}
    ordered["average"] = sum(scores.values()) / len(TASKS)
    print(json.dumps(ordered, indent=2))

if __name__ == "__main__":
    main()
