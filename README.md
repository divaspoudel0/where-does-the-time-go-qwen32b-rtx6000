# Where Does the Time Go? Profiling Qwen2.5-32B-Instruct on a Single RTX Pro 6000

> **Status:** Harness and run complete on NVIDIA RTX Pro 6000 Blackwell (~96 GB). Raw data in `results/`, figures in `figures/`. Run command in Section 6.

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

See `docs/METHODOLOGY.md`. Short version: CUDA-event timing with `torch.cuda.synchronize()`, peak-memory stats reset per trial, 3 warm-up (discarded) + 2-3 timed repeats (stated per table), bootstrap 95% CI not recomputed for the small repeat counts, OOM caught and recorded, resumable CSV writes, one process per experiment.

## 3.5 Related work

- Recasens et al., "Mind the Memory Gap: Unveiling GPU Bottlenecks in Large-Batch LLM Inference" (IEEE Cloud 2025) — large-batch LLM inference stays memory-bound (DRAM bandwidth), challenging the compute-bound assumption. Our measured decode latency being nearly flat with context is consistent with this; our data alone cannot confirm bandwidth saturation.
- Siavashi et al., "Dissecting GPU Utilization for LLM Inference on Nvidia Hopper" — a single SM-utilization percentage hides fragment fill and occupancy; kernel-level, beyond our request-level scope.
- Shewale et al., "PrefixBench-H100: Characterizing Prefix Reuse and Time-to-First-Token in H100 LLM Serving" — TTFT/prefix-reuse characterization; our synthetic random inputs have no shared prefixes, so prefix-reuse benefits are out of scope.
- Jin et al., "LLMVisor: A Real-Time Latency Attribution Model for Multi-Tenant LLM Serving" — roofline-guided piecewise-linear latency attribution over FLOPs and memory I/O; our linear model is a simpler variant.

## 4. Results

### 4.1 Prefill vs prompt length (T1)

| Prompt length (tokens) | Prefill T1 (ms) | n |
|---|---|---|
| 128 | 72.9 | 2 |
| 256 | 85.5 | 2 |
| 512 | 123.6 | 2 |
| 1024 | 221.9 | 3 |
| 2048 | 432.6 | 3 |
| 4096 | 835.4 | 3 |

Decode ms per generated token (context = prompt + ~64): ~59-62 ms/token across all lengths (16.2-16.9 tok/s), nearly flat with context.

![Prefill](figures/prefill_vs_prompt.png)
![Decode](figures/decode_vs_context.png)

### 4.2 Memory vs context length

M0 = 61.03 GiB. KV per token (theoretical, fp16) = 256 KiB (2 * 64 layers * 8 KV heads * 128 head_dim * 2 bytes).

| Prompt length | Measured growth (MiB) | Theoretical KV (MiB) | Ratio |
|---|---|---|---|
| 128 | 67.3 | 32.0 | 2.1x |
| 256 | 124.8 | 64.0 | 1.95x |
| 512 | 241.4 | 128.0 | 1.89x |
| 1024 | 470.2 | 256.0 | 1.84x |
| 2048 | 926.2 | 512.0 | 1.81x |
| 4096 | 1843.2 | 1024.0 | 1.81x |

Measured growth is ~1.8-2.1x the theoretical KV line; the gap is consistent with activations and allocator overhead, which the measurements alone cannot fully separate.

![Memory](figures/memory_vs_context.png)

### 4.3 Batch scaling (prompt 512 and 1024, 128 new tokens)

| Prompt | Batch | Throughput (gen tok/s) | Peak allocated (GiB) |
|---|---|---|---|
| 512 | 1 | 16.6 | 61.26 |
| 512 | 2 | 31.8 | 61.49 |
| 512 | 4 | 61.1 | 61.94 |
| 512 | 8 | 114.1 | 62.82 |
| 1024 | 1 | 16.3 | 61.49 |
| 1024 | 2 | 30.7 | 61.94 |
| 1024 | 4 | 57.3 | 62.82 |
| 1024 | 8 | 101.9 | 64.61 |

Throughput scales near-linearly with batch size up to 8; no OOM observed at batch 8 (largest tested). Largest batch that fits was not pushed to OOM in this run.

![Batch 512](figures/batch_plen512.png)
![Batch 1024](figures/batch_plen1024.png)

### 4.4 Latency model (stretch)

Prefill: T = 0.134 * L + 53.9 ms. Decode: ms/tok = 0.00138 * context + 59.0.

Held-out error (not tuned on these points):
- Prompt 1024 (129 new tokens): prefill +78.3%, decode +10.6%.
- Prompt 3072 (129 new tokens): prefill -24.3%, decode +3.1%.
- Output length 64 / 256 (prompt 512): decode error ~0.0-0.1%.

The linear prefill model extrapolates poorly to 1024 (under-predicts); decode model is accurate.

![Pred vs measured](figures/pred_vs_measured.png)

### 4.5 Manual-loop cross-check

Gap between manual forward loop and `generate`-based decode: 6.0% (prompt 256), 1.4% (1024), 2.1% (2048). All under 10%.

### 4.6 Profiler trace

Single-configuration illustration (prompt 1024, 4 new tokens): top CUDA ops in `results/summary/profiler_top.txt`. Not a general finding.

### 4.7 Time-budget simulation

Synthetic 6 requests: naive fixed 128 tokens = 46.2 s (over a 5 s budget); model-capped (8-16 tokens) = 4.6 s (within budget). Timing outcome only; no quality claim.

## 5. What this does not show

- Single GPU type and one model (bf16 32B). Synthetic inputs; identical-prompt batching. Request-level timing; no kernel-level insight beyond the single-config trace. No quality measurements. Thermal/shared-GPU variability. Repeats: 2-3 (not 10) due to runtime; stated per table.

## 6. Reproduce

```
export DRYRUN=0
export MODEL_ID=Qwen/Qwen2.5-32B-Instruct
export TORCH_DTYPE=bfloat16
export REPEATS=3
export WARMUP=1
bash scripts/run_all.sh
```

Expected runtime: several hours of GPU time on RTX Pro 6000.

## 7. Raw data

- `results/env/` environment report.
- `results/raw/` per-trial CSVs.
- `results/summary/` aggregated tables and model evaluation.
- `figures/` plots.
