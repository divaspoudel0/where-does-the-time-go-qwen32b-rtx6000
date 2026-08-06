#!/bin/bash
set -e
export DRYRUN=1
export MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-0.5B-Instruct}"
export TORCH_DTYPE="${TORCH_DTYPE:-float32}"
export REPEATS="${REPEATS:-3}"
export WARMUP="${WARMUP:-1}"
mkdir -p results/env results/raw results/summary figures
python -m src.env_report
python -m src.bench_latency --prompt-lens "128,256,512" --repeats "$REPEATS" --warmup "$WARMUP" --decode-new-tokens 129
python -m src.run_crosscheck
python -m src.bench_memory --prompt-lens "128,256,512"
python -m src.bench_batch --prompt-lens "128,256" --batch-sizes "1,2,4" --new-tokens 32 --repeats "$REPEATS" --warmup "$WARMUP"
python -m src.fit_latency_model
python -m src.make_plots
echo "ALL DONE"
