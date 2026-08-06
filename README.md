# Where Does the Time Go? Profiling Qwen2.5-72B-Instruct-AWQ Inference on a Single RTX Pro 6000

> **Status:** Harness complete; execution pending on the target GPU (NVIDIA RTX Pro 6000 Blackwell, ~96 GB). No measured results are included yet. Run `bash scripts/run_all.sh` on the target machine to populate `results/` and `figures/`.

## 1. Question

How does single-GPU LLM inference time divide between prefill and decode, how does GPU memory grow with context length (and how does measured KV-cache growth compare with the theoretical value from the model config), how many parallel samples fit on one GPU, and can a simple latency model fitted from these measurements predict held-out configurations?

## 2. Setup

- **Hardware (target):** NVIDIA RTX Pro 6000 Blackwell, ~96 GB VRAM.
- **Software:** Python, PyTorch, Transformers, pynvml (see `requirements.txt`).
- **Model:** `Qwen/Qwen2.5-72B-Instruct-AWQ` (default; override with `MODEL_ID`). License per model card.
- **Inputs:** synthetic `input_ids` of exact length, sampled from the vocabulary with a fixed seed, excluding special tokens. Content does not change compute for a dense transformer.
- **Decoding:** greedy, `use_cache=True`, `min_new_tokens == max_new_tokens`.

## 3. Methods

See `docs/METHODOLOGY.md` for the full method. Short version: CUDA-event timing with synchronization, peak-memory stats reset per trial, 3 warm-up + 10 timed repeats (5 for slowest), bootstrap 95% CI of median (10,000 resamples, fixed seed), OOM caught and recorded, resumable CSV writes.

## 4. Results

To be populated after the run. Summary CSVs will appear in `results/summary/` and figures in `figures/`.

## 5. What this does not show

- Single GPU type and one model/quantization.
- Synthetic inputs; identical-prompt batching.
- Request-level timing; no kernel-level insight (except optional single-config profiler trace).
- No quality measurements.
- Thermal and shared-GPU variability; number of repeats.

## 6. Reproduce

```
export DRYRUN=0
export MODEL_ID=Qwen/Qwen2.5-72B-Instruct-AWQ
export TORCH_DTYPE=bfloat16
export REPEATS=10
export WARMUP=3
bash scripts/run_all.sh
```

Expected runtime: up to ~3 hours of GPU time.

## 7. Raw data

- `results/env/` environment report.
- `results/raw/` per-trial CSVs.
- `results/summary/` aggregated tables and model evaluation.
- `figures/` plots.
