#!/bin/bash
set -e
export DRYRUN="${DRYRUN:-0}"
export MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-32B-Instruct}"
export TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
export REPEATS="${REPEATS:-5}"
export WARMUP="${WARMUP:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PYBIN=/tmp/uv-venv/bin/python
[ -x "$PYBIN" ] || PYBIN=python
mkdir -p results/env results/raw results/summary figures
cd "$(dirname "$0")/.."
$PYBIN -m src.env_report
$PYBIN -m src.bench_latency --prompt-lens "128,256,512,1024,2048,4096" --repeats "$REPEATS" --warmup "$WARMUP" --decode-new-tokens 129
CROSS_LENS="256,1024,2048" $PYBIN -m src.run_crosscheck
$PYBIN -m src.bench_memory --prompt-lens "128,256,512,1024,2048,4096"
$PYBIN -m src.bench_batch --prompt-lens "512,1024" --batch-sizes "1,2,4,8,16,32" --new-tokens 128 --repeats "$REPEATS" --warmup "$WARMUP"
$PYBIN -m src.fit_latency_model
$PYBIN -m src.summarize
$PYBIN -m src.make_plots
echo "ALL DONE"
