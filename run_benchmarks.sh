#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
RESULTS_DIR="${2:-./benchmark_results}"

echo "[1/4] Disaggregated Baseline (pbs=4, g=8, max_new=128, no opt)"
python train_script.py \
  --model-name "$MODEL_NAME" \
  --mode disaggregated \
  --steps 5 \
  --prompt-batch-size 4 \
  --group-size 8 \
  --max-new-tokens 128 \
  --max-tokens-per-microbatch 512 \
  --grad-accum-steps 2 \
  --results-dir "$RESULTS_DIR"

echo "[2/4] Disaggregated + Prefix Caching + Group n"
python train_script.py \
  --model-name "$MODEL_NAME" \
  --mode disaggregated \
  --steps 5 \
  --prompt-batch-size 4 \
  --group-size 8 \
  --max-new-tokens 128 \
  --max-tokens-per-microbatch 512 \
  --grad-accum-steps 2 \
  --prefix-caching \
  --group-n \
  --results-dir "$RESULTS_DIR"

echo "[3/4] Disaggregated + Prefix Caching + Group n + Length Bucketing"
python train_script.py \
  --model-name "$MODEL_NAME" \
  --mode disaggregated \
  --steps 5 \
  --prompt-batch-size 4 \
  --group-size 8 \
  --max-new-tokens 128 \
  --max-tokens-per-microbatch 512 \
  --grad-accum-steps 2 \
  --prefix-caching \
  --group-n \
  --length-bucketing \
  --results-dir "$RESULTS_DIR"

echo "[4/4] Colocate Mode (pbs=2, g=8, max_new=64, all opt)"
python train_script.py \
  --model-name "$MODEL_NAME" \
  --mode colocate \
  --steps 5 \
  --prompt-batch-size 2 \
  --group-size 8 \
  --max-new-tokens 64 \
  --max-tokens-per-microbatch 512 \
  --grad-accum-steps 2 \
  --prefix-caching \
  --group-n \
  --length-bucketing \
  --results-dir "$RESULTS_DIR"