# ErgoLLM

Code for **ErgoLLM: Codebook-Free LLM Compression via Ergodic Torus Dynamics and First-Hitting-Time Coding**.

ErgoLLM compresses targeted linear weights using deterministic torus-orbit candidates, Gaussian transport, multi-stage residual coding, adaptive Rice/fixed-length index encoding, and sparse FP16 corrections. This repository distributes source code only, not model weights, datasets, caches, or experiment results.

## Installation

Use Linux, Python 3.11, and a CUDA-capable NVIDIA GPU. The paper experiments used NVIDIA H20 GPUs.

```bash
git clone https://github.com/wjjkhl/ErgoLLM.git
cd ErgoLLM
conda create -n ergollm python=3.11 -y
conda activate ergollm
```

Install a CUDA-compatible PyTorch build for your GPU and driver. The audited runs used PyTorch 2.10.0. Install the other dependencies using the recorded versions:

```bash
pip install "transformers==4.55.4" "datasets==4.4.1" "lm_eval==0.4.9.2" \
  "safetensors==0.7.0" "accelerate==1.12.0" "numpy==2.2.6" \
  "scipy==1.16.3" "matplotlib==3.10.8" "sacrebleu==2.5.1" \
  "rouge-score==0.1.2" "sentencepiece==0.2.1" tqdm nltk protobuf
```

Obtain the original base-model checkpoints with appropriate access permissions:

| Model label | Hugging Face checkpoint | Environment variable |
|---|---|---|
| llama2 | meta-llama/Llama-2-7b-hf | ERGOLLM_LLAMA2_MODEL |
| llama3 | meta-llama/Meta-Llama-3-8B | ERGOLLM_LLAMA3_MODEL |
| opt | facebook/opt-6.7b | ERGOLLM_OPT_MODEL |

Point each environment variable to its local checkpoint directory (configuration, tokenizer, and weights). Only the models you intend to run are needed.

```bash
export ERGOLLM_LLAMA2_MODEL=/path/to/Llama-2-7b-hf
export ERGOLLM_LLAMA3_MODEL=/path/to/Meta-Llama-3-8B
export ERGOLLM_OPT_MODEL=/path/to/opt-6.7b
export HF_DATASETS_CACHE="$HOME/.cache/huggingface/datasets"
export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg
```

Alternatively, use the corresponding checkpoint subdirectories under `models/`. The dedicated reproduction drivers operate offline. Prepare the dataset cache beforehand using the standard lm-eval task definitions, with network access during preparation:

```bash
python -c "from lm_eval.tasks import TaskManager, get_task_dict; get_task_dict(['openbookqa','arc_easy','winogrande','hellaswag','piqa','truthfulqa_gen','gsm8k'], task_manager=TaskManager())"

python reproduction/scripts/audit_eval.py --preflight \
  --tasks openbookqa arc_easy winogrande hellaswag piqa truthfulqa_gen gsm8k \
  --output reproduction/results/preflight.json
```

The strict TruthfulQA helper additionally verifies the installed task-source hashes and dataset fingerprint/hash. Different dataset revisions or modified task implementations may fail these checks even with the same package versions.

## Compression and decoding

The main entry point writes compressed tensor payloads and manifests locally. For the three-stage Quality profile:

```bash
python main.py --model_path "$ERGOLLM_LLAMA3_MODEL" \
  --run quality --K 4 --use_3stage --dtype float16 \
  --group_subchunk 32768 --after_dir compressed_output/llama3_k4 \
  --tasks piqa hellaswag --eval_batch_size 4
```

For the two-stage Size profile:

```bash
python main.py --model_path "$ERGOLLM_LLAMA3_MODEL" \
  --run size --K 8 --dtype float16 --group_subchunk 32768 \
  --after_dir compressed_output/llama3_k8
```

Decode a saved Size payload into the original model and evaluate it:

```bash
python main.py --model_path "$ERGOLLM_LLAMA3_MODEL" \
  --eval_only_from compressed_output/llama3_k8/size \
  --dtype float16 --tasks piqa hellaswag --eval_batch_size 4
```

Quality is evaluated after encoding; Size can be evaluated separately with `--eval_only_from`. Use a fresh output directory for each run. The `--overwrite` option permits replacing existing output. Run `python main.py --help` for all options.

| Profile | Block dimension K | Epsilon schedule | Scaling | Patch cap |
|---|---|---|---|---|
| Quality | 4 or 8 | 0.15, 0.08, 0.05 | Row/column RMS | 15% |
| Size | 4 or 8 | 0.18, 0.10 | Row RMS | 5% |

Both profiles use search depth 16384, search window 4096, refinement length 64 per stage, initial compression seed 3047, one scaling pass, and scaling epsilon 1e-6. Requested MaxAbs/MAE/RMSE targets are 0.004/0.0005/0.0008 for Quality and 0.02/0.002/0.005 for Size. These are encoder targets, not strict guarantees on decoded errors.

## Paper evaluation protocol

For Table 1, use the dedicated reproduction scripts instead of the generic evaluation defaults. Classification tasks report zero-shot `acc,none`. TruthfulQA reports `bleu_acc,none` (BLEU reference-discrimination accuracy, not normalized BLEU or MC2); GSM8K reports five-shot `exact_match,strict-match`. The aggregate is the unrounded arithmetic mean of the seven scores.

### Original model

```bash
python reproduction/scripts/audit_eval.py \
  --model_path "$ERGOLLM_LLAMA3_MODEL" --dtype float16 \
  --tasks openbookqa arc_easy winogrande hellaswag piqa \
  --num_fewshot 0 --seed 3047 --batch_size 4 \
  --output reproduction/results/llama3_original_classification.json

python reproduction/scripts/baseline_generation_protocol.py \
  --model-label llama3 --run-label llama3_original_generation \
  --truthfulqa-bleu --gsm8k-five-shot --memory-fraction 0.95 --memory-gib 30

python reproduction/scripts/paper_scores.py \
  reproduction/results/llama3_original_classification.json \
  reproduction/results/llama3_original_generation_eval_truthfulqa_gen.json \
  reproduction/results/llama3_original_generation_eval_gsm8k_5shot.json
```

### Compressed model

```bash
python reproduction/scripts/full_model_audit_v5.py \
  --model-label llama3 --K 4 --profile quality \
  --run-label llama3_k4_quality --dtype float16 --group-subchunk 32768 \
  --batch-size 4 --memory-fraction 0.95 --memory-gib 30 \
  --truthfulqa-bleu --gsm8k-five-shot

python reproduction/scripts/paper_scores.py \
  reproduction/results/llama3_k4_quality_eval_*.json
```

Repeat for `llama2`, `llama3`, and `opt`, K=4 or 8, and profile `quality` or `size`. Use unique run labels. The reproduction driver uses three Quality stages and two Size stages by default. It decodes weights in memory and does not save compressed or reconstructed weight checkpoints. Classification uses seed 3047; generation uses seed 1234, batch size 16, and a 256-token generation cap. TruthfulQA retains the standard six built-in prompt examples.

The reports contain targeted tensor bytes, patch counts, codec choices, reconstruction errors, and timing. Payload ratio is compressed tensor bytes divided by targeted FP16 bytes; storage saving is one minus the ratio. Untouched parameters and serialization overhead are accounted for separately. Evaluation uses dense reconstructed weights; the reported storage saving is not an end-to-end compressed-inference memory or speed measurement.

Adjust the GPU memory fraction, memory cap, and classification batch size to suit your device. Keep the generation protocol fixed for comparison with the paper.

## Ablation, sensitivity, and mechanism analysis

```bash
python reproduction/scripts/variant_model_audit_v2.py \
  --variant no_firsthit --run-label llama3_no_firsthit --memory-fraction 0.95

python reproduction/scripts/variant_model_audit_v3_strict_zero.py \
  --variant no_patch --run-label llama3_no_patch --memory-fraction 0.95

python reproduction/scripts/validate_patch_cap_equivalence.py \
  reproduction/results/llama3_k4_quality.json

python reproduction/scripts/micro_hit_and_patch_probe.py
python reproduction/scripts/compression_matrix_probe.py
python reproduction/scripts/compression_corrected_probe.py
python reproduction/scripts/figure_array_audit.py
python reproduction/scripts/codec_roundtrip_cpu_audit.py
```

Other variants: `full`, `no_transport`, `no_scaling`, `no_multistage`, `seed3048`, `seed3049`, `seed3050`, `strict_eps`, and `loose_eps`. Use the corrected zero-cap driver for the no-patch ablation. The 5% and 10% patch caps are conditional equivalence checks against the full configuration, and the no-Rice comparison is a fixed-length byte counterfactual, not an independent model evaluation.

The matrix probes target zero-based layer 10 `self_attn.q_proj` of LLaMA-3-8B. The corrected distance/precision probe is a single-matrix diagnostic. The anisotropy script checks all down-projection layers. The integer codec test runs on CPU and refuses to overwrite its existing report. For histogram diagnostics, run `python reproduction/scripts/mechanism_statistics_fixed.py --help`.

General exploratory utilities:

```bash
python analysis.py --model_path "$ERGOLLM_LLAMA3_MODEL" \
  --dtype float16 --layer 10 --name self_attn.q_proj \
  --out_dir outputs/mechanism --analysis all

python experiments.py rq5 --help
python experiments.py rq6 --help
python Ablation.py --help
bash run_all.sh --help
```

These general utilities have different default task lists and metrics. Use the dedicated reproduction drivers for the paper's protocol. The historical matched-budget SVD/PQ/RVQ implementation (Table 6) is not included. Timing depends on the device and workload; shared-device measurements are not isolated inference benchmarks.

## Repository layout

| Path | Purpose |
|---|---|
| `compression_core.py` | Orbit generation, transport, residual search, scaling, patching, and index encoding/decoding |
| `main.py` | Compression, payload export, and model decoding |
| `eval_adapter.py`, `eval_baseline.py` | Generic evaluation and original-model evaluation |
| `experiments.py`, `Ablation.py`, `analysis.py` | General ablation, sensitivity, timing, and mechanism analysis |
| `run_all.sh` | General batch launcher |
| `reproduction/scripts/` | Paper-protocol evaluation, diagnostics, scoring, and validation |

Local outputs in `reproduction/results/`, `reproduction/logs/`, `compressed_output/`, and `outputs/` are ignored by Git, along with model files and caches. Do not commit generated artifacts. The comment-free source revision retains the compression algorithm; the cap validator recognizes the two explicitly pinned, algorithm-equivalent core revisions for new and historical reports.
