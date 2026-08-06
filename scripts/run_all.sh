#!/bin/bash
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
PYBIN="${PYBIN:-python}"
RUN_ID="${RUN_ID:-v2-$(date -u +%Y%m%dT%H%M%SZ)}"
export RUN_ID
mkdir -p results/env results/raw results/summary results/logs figures
LOG="results/logs/run_all.log"
FAILURES="results/logs/failures.txt"
: > "$FAILURES"

run_phase() {
  name="$1"
  shift
  echo "START $name $(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG"
  if "$PYBIN" "$@" 2>&1 | tee -a "$LOG"; then
    echo "OK $name" | tee -a "$LOG"
  else
    echo "FAIL $name" | tee -a "$LOG"
    echo "$name" >> "$FAILURES"
  fi
}

run_phase env_probe -m llmprof.env_probe
run_phase latency -m llmprof.bench_latency
run_phase memory -m llmprof.bench_memory
run_phase batch -m llmprof.bench_batch
run_phase latency_model -m llmprof.fit_latency_model
run_phase crosscheck -m llmprof.bench_crosscheck
run_phase input_robustness -m llmprof.input_robustness
run_phase summarize -m llmprof.summarize
run_phase figures figures/make_figures.py

echo "DONE run_id=$RUN_ID failures=$(wc -l < "$FAILURES")" | tee -a "$LOG"
