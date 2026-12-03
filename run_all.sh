#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash run_all.sh MODEL [baseline|profiles|rq4|rq5|rq6|ablation|analysis ...]"
    echo 'With no stages, run them all. Results go under ${ERGOLLM_RESULTS_ROOT:-$HOME/ErgoLLM-results}.'
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
if (( $# == 0 )); then
    usage >&2
    exit 2
fi
model=${1%/}
shift
stages=("$@")
if (( ${#stages[@]} == 0 )); then
    stages=(baseline profiles rq4 rq5 rq6 ablation analysis)
fi
for stage in "${stages[@]}"; do
    case "$stage" in
        baseline|profiles|rq4|rq5|rq6|ablation|analysis) ;;
        *) usage >&2; exit 2 ;;
    esac
done

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model_results="${ERGOLLM_RESULTS_ROOT:-$HOME/ErgoLLM-results}/${model##*/}"
mkdir -p -- "$model_results"
run_dir=$(mktemp -d -- "$model_results/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
export MPLBACKEND="${MPLBACKEND:-Agg}"
tasks=(wikitext lambada_openai piqa hellaswag winogrande arc_easy arc_challenge
       boolq openbookqa sciq mathqa truthfulqa_mc2 gsm8k)
eval_args=(--tasks "${tasks[@]}" --eval_batch_size 1)

run() {
    local label=$1 script=$2
    shift 2
    python -u "$repo_dir/$script" "$@" 2>&1 | tee "$run_dir/$label.log"
}

echo "Writing results to $run_dir"
for stage in "${stages[@]}"; do
    case "$stage" in
        baseline)
            run baseline eval_baseline.py --model_path "$model" --tasks "${tasks[@]}" --batch_size 1
            ;;
        profiles)
            run profiles main.py --model_path "$model" --run both --use_3stage \
                --after_dir "$run_dir/profiles" "${eval_args[@]}"
            run size_eval main.py --model_path "$model" --eval_only_from "$run_dir/profiles/size" "${eval_args[@]}"
            ;;
        rq4|rq5)
            run "$stage" experiments.py "$stage" --model_path "$model" --after_root "$run_dir" --do_eval "${eval_args[@]}"
            ;;
        rq6)
            run rq6 experiments.py rq6 --model_path "$model" --after_root "$run_dir"
            ;;
        ablation)
            run ablation Ablation.py --model_path "$model" --after_root "$run_dir/ablation" --do_eval "${eval_args[@]}"
            ;;
        analysis)
            run analysis analysis.py --model_path "$model" --out_dir "$run_dir/analysis" --analysis all
            ;;
    esac
done
echo "Completed ${stages[*]}. Results are in $run_dir"
