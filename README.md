# Where Does the Time Go? Profiling Qwen2.5-32B-Instruct on a Single RTX Pro 6000

> **Status:** Harness and rerun complete on NVIDIA RTX Pro 6000 Blackwell (~96 GB) with 5 timed repeats. Raw data in `results/`, figures in `figures/`, full console log in `results/logs/run_all.log`. Run command in Section 6.

## 1. Question

How does single-GPU LLM inference time divide between prefill and decode, how does GPU memory grow with context length (and how does measured growth compare with the theoretical KV value from the model config), how many parallel samples fit on one GPU, and can a simple latency model fitted from these measurements predict held-out configurations?

## 2. Setup

- **Hardware:** NVIDIA RTX Pro 6000 Blackwell Server Edition, 96 GB VRAM, driver 595.71.05, CUDA 13.0.
- **Software:** Python 3.13.11, PyTorch 2.11.0+cu130, Transformers 5.20.1, pynvml 13.0.1.
- **Model:** `Qwen/Qwen2.5-32B-Instruct` (bf16, no quantization). M0 (allocated after load) = 61.03 GiB.
- **Inputs:** synthetic `input_ids` of exact length, sampled from the vocabulary with a fixed seed, excluding special tokens.
- **Decoding:** greedy, `use_cache=True`, `min_new_tokens == max_new_tokens` (129 new tokens for decode study).
- **License:** see the model card.

## 3. Methods

See `docs/METHODOLOGY.md`. Short version: CUDA-event timing with `torch.cuda.synchronize()`, peak-memory stats reset per trial, 1 warm-up (discarded) + 5 timed repeats, bootstrap 95% CI computed from n=5, OOM caught and recorded, resumable CSV writes, one process per experiment.

## 3.5 Related work

- Recasens et al., "Mind the Memory Gap: Unveiling GPU Bottlenecks in Large-Batch LLM Inference" (IEEE Cloud 2025) — large-batch LLM inference stays memory-bound (DRAM bandwidth), challenging the compute-bound assumption. Our measured decode latency being nearly flat with context is consistent with this; our data alone cannot confirm bandwidth saturation.
- Siavashi et al., "Dissecting GPU Utilization for LLM Inference on Nvidia Hopper" — a single SM-utilization percentage hides fragment fill and occupancy; kernel-level, beyond our request-level scope.
- Shewale et al., "PrefixBench-H100: Characterizing Prefix Reuse and Time-to-First-Token in H100 LLM Serving" — TTFT/prefix-reuse characterization; our synthetic random inputs have no shared prefixes, so prefix-reuse benefits are out of scope.
- Jin et al., "LLMVisor: A Real-Time Latency Attribution Model for Multi-Tenant LLM Serving" — roofline-guided piecewise-linear latency attribution over FLOPs and memory I/O; our linear/quadratic fit is a much simpler variant.

## 4. Results

### 4.1 Prefill vs prompt length (T1)

Median prefill T1 from `results/summary/prefill_summary.csv` (95% bootstrap CIs in the CSV):

| Prompt length (tokens) | Prefill T1 (ms) | n |
|---|---|---|
| 128 | 72.30 | 5 |
| 256 | 82.92 | 5 |
| 512 | 122.66 | 5 |
| 1024 | 216.22 | 5 |
| 2048 | 434.67 | 5 |
| 4096 | 835.84 | 5 |

Median decode time from `results/summary/decode_summary.csv`: 58.69-60.94 ms/token across prompt lengths 128-4096 (16.4-17.0 tok/s), nearly flat with context.

![Prefill](figures/prefill_vs_prompt.png)
![Decode](figures/decode_vs_context.png)

### 4.2 Memory vs context length

M0 = 61.03 GiB (`results/raw/M0.json`). KV per token (theoretical, fp16) = 256 KiB (2 * 64 layers * 8 KV heads * 128 head_dim * 2 bytes). Each setting was measured once; `results/summary/memory_summary.csv` records the single observation and theoretical value.

| Prompt length | Measured growth (MiB) | Theoretical KV (MiB) | Ratio |
|---|---|---|---|
| 128 | 66.4 | 32.0 | 2.08x |
| 256 | 123.8 | 64.0 | 1.93x |
| 512 | 238.4 | 128.0 | 1.86x |
| 1024 | 467.7 | 256.0 | 1.83x |
| 2048 | 926.2 | 512.0 | 1.81x |
| 4096 | 1843.2 | 1024.0 | 1.80x |

Measured growth is ~1.8-2.1x the theoretical KV line; the gap is consistent with activations and allocator overhead, which the measurements alone cannot fully separate.

![Memory](figures/memory_vs_context.png)

### 4.3 Batch scaling (prompt 512 and 1024, 128 new tokens)

Median throughput and peak allocated memory from `results/summary/batch_summary.csv` (n=5 each; 95% bootstrap CIs in the CSV):

| Prompt | Batch | Throughput (gen tok/s) | Peak allocated (GiB) |
|---|---|---|---|
| 512 | 1 | 16.8 | 61.26 |
| 512 | 2 | 32.0 | 61.48 |
| 512 | 4 | 61.6 | 61.93 |
| 512 | 8 | 114.8 | 62.83 |
| 512 | 16 | 201.9 | 64.62 |
| 512 | 32 | 335.5 | 68.20 |
| 1024 | 1 | 16.6 | 61.48 |
| 1024 | 2 | 31.0 | 61.93 |
| 1024 | 4 | 57.8 | 62.83 |
| 1024 | 8 | 102.7 | 64.62 |
| 1024 | 16 | 169.4 | 68.20 |
| 1024 | 32 | 247.4 | 75.37 |

Throughput scales sub-linearly as batch grows; no OOM occurred at batch 32 in the main run.

A separate OOM-boundary sweep tested batches 64/96/128 (`results/raw/batch_limit.csv`, 3 repeats each):

| Prompt | Batch | Median throughput (gen tok/s) | Median peak allocated (GiB) | Status |
|---|---|---|---|---|
| 512 | 64 | 483.1 | 75.37 | ok |
| 512 | 96 | 556.9 | 82.53 | ok |
| 512 | 128 | 606.3 | 89.70 | ok |
| 1024 | 64 | 313.5 | 89.70 | ok |
| 1024 | 96 | — | — | oom |
| 1024 | 128 | — | — | oom |

The largest fitting batch among tested sizes is 128 at prompt 512 and 64 at prompt 1024; boundary sizes between 64 and 96 were not tested at prompt 1024.

![Batch 512](figures/batch_plen512.png)
![Batch 1024](figures/batch_plen1024.png)

### 4.4 Latency model (stretch)

Fits from `results/summary/latency_model_coefs.json`:

- Prefill linear: $T = 0.1953L + 34.71$ ms.
- Prefill quadratic: $T = 1.609\times10^{-6}L^2 + 0.1886L + 37.27$ ms.
- Decode: $\mathrm{ms/tok} = 0.000519\times\mathrm{context} + 58.69$.
- Config-derived peak estimate: $2.67\times10^{14}$ FLOPs (estimate, not measured).

Held-out error from `results/summary/latency_model_eval.csv` (not tuned on these points):

| Held-out case | Prefill linear err | Prefill quadratic err | Decode err |
|---|---|---|---|
| Prompt 1024, 129 new tokens | 72.5% | 72.9% | 8.4% |
| Prompt 3072, 129 new tokens | 2.9% | 2.5% | 0.7% |
| Prompt 512, 64 new tokens | 9.9% | 9.6% | 0.01% |
| Prompt 512, 256 new tokens | 11.3% | 10.9% | 0.10% |

The quadratic term does not rescue the prompt-1024 held-out case; decode prediction is accurate across held-out output lengths.

![Pred vs measured](figures/pred_vs_measured.png)

### 4.5 Manual-loop cross-check

Gap between manual forward loop and `generate`-based decode from `results/raw/crosscheck.csv`: 7.8% (prompt 256), 1.0% (1024), 1.0% (2048). All under 10%. The prompt-256 row also has an unusually high `generate_T1_ms` value; it is retained as measured rather than removed.

### 4.6 Profiler trace

Single-configuration illustration (prompt 1024, 4 new tokens): top CUDA ops in `results/summary/profiler_top.txt`. Not a general finding.

### 4.7 Time-budget simulation

Synthetic 6 requests: naive fixed 128 tokens = 45.7 s (over a 5 s budget); model-capped (8-16 tokens) = 4.6 s (within budget). Timing outcome only; no quality claim.

## 5. What this does not show

- Single GPU type and one model (bf16 32B). Synthetic inputs; identical-prompt batching. Request-level timing; no kernel-level insight beyond the single-config trace. No quality measurements. Thermal/shared-GPU variability. Repeats: 5 timed for main latency/batch, 3 timed for OOM sweep, 1 observation per memory setting; OOM boundary sampled only at the listed batch sizes.

## 6. Reproduce

```
export DRYRUN=0
export MODEL_ID=Qwen/Qwen2.5-32B-Instruct
export TORCH_DTYPE=bfloat16
export REPEATS=5
export WARMUP=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash scripts/run_all.sh
```

Expected runtime: several hours of GPU time on RTX Pro 6000.

## 7. Raw data

- `results/env/` environment report.
- `results/raw/` per-trial CSVs, including `batch_limit.csv` from the OOM sweep.
- `results/summary/` aggregated tables and model evaluation, including `batch_limit_summary.csv`.
- `results/logs/run_all.log` and `results/logs/batch_limit.log` full console logs.
- `figures/` plots.
