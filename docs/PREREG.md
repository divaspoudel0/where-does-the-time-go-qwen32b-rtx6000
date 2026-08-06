# Pre-registration — v2

Frozen before v2 measurements on 2026-11-29. Any later change needs a dated amendment in this file.

## Question

On one RTX PRO 6000 Blackwell Server Edition GPU with Qwen2.5-32B-Instruct (bf16), how do TTFT and ITL vary with context length, how does exact KV-cache memory growth compare with measured residual and allocator overhead, how does batch throughput scale until OOM, and can a simple latency model fitted on training lengths predict held-out prompt/output lengths?

## Fixed configuration

- GPU: identify edition from `nvidia-smi`; use the Server Edition bandwidth only if that is what is reported.
- Model: `Qwen/Qwen2.5-32B-Instruct`.
- Dtype: bfloat16.
- Attention: `sdpa` via `ATTN_IMPL`; record actual `config._attn_implementation`.
- Quantization: none.
- `trust_remote_code`: disabled.
- Decoding: greedy, forced output length via `min_new_tokens == max_new_tokens`, `use_cache=True`.
- Inputs: synthetic token IDs of exact requested length, fixed seed 20261129, special token IDs excluded.
- Randomness: no sampling; seed recorded for reproducibility.
- Software/library versions and git commit recorded on every CSV row.

## Metrics

- TTFT = `generate(max_new_tokens=1)` wall time synchronized to CUDA, including the first generated token.
- ITL/TPOT = `(T_N - TTFT) / (N - 1)`, where `T_N` is `generate(max_new_tokens=N)` wall time.
- System throughput = generated tokens / elapsed request time.
- Exact KV bytes = sum of `numel() * element_size()` over every key and value tensor in the returned cache object.
- Residual bytes = `max(0, peak_allocated - M0 - exact_kv_bytes)`; this is a residual, not a direct activation measurement.
- Allocator gap = `peak_reserved - peak_allocated` at the same point.
- Bandwidth/GEMM ceiling values are derived comparisons against published peak rates, not measured hardware counters.

## Repeats and timing

- Warm-up: 3 untimed calls for every new shape, including held-out and batch shapes.
- Latency/ITL: 10 timed repeats because each trial is under 10 s.
- Memory: 5 timed repeats per setting.
- Batch: 5 timed repeats per setting.
- Crosscheck: 5 timed repeats per setting.
- Held-out evaluation: 10 timed repeats for short outputs and 5 for longer outputs if a trial reaches 10 s.
- Timing: CUDA events plus `torch.cuda.synchronize()`; CPU fallback uses `time.perf_counter()`.
- Interleaving: outer loop over repeat index, inner loop over configurations, fixed seed derived from repeat index.
- State capture per trial: SM clock, memory clock, temperature, power draw, throttle reasons, other GPU processes.

## Outlier policy

- Flag any raw value greater than 3x the setting median.
- Never delete or edit a raw row.
- Summaries report all-trial median/IQR/min/max and the same statistics after removing flagged rows, with both sample counts.
- If flags concentrate in the first repeat of a setting, append one more full repeat of that setting and report it rather than silently excluding the original trials.
- Bootstrap CIs are not reported because the v1 n=5 intervals collapsed to min/max.

## Planned phases

1. Environment and provenance check.
2. TTFT/ITL vs prompt lengths `[128, 256, 512, 1024, 2048, 4096]` with `N=129`.
3. Exact cache-memory growth at prompt lengths `[128, 512, 1024, 2048, 4096]`; 8 decode steps for cache capture.
4. Batch scaling at prompt lengths `[512, 1024]` with `N=64`, sizes `[1, 2, 4, 8, 16, 32, 64]`, then bisection to within a factor of 4 around the OOM boundary.
5. Derived bandwidth and GEMM ceiling comparisons from the same measured rows.
6. Held-out latency model: train on prompt lengths `[128, 256, 512, 1024, 2048, 4096]`; hold out `[768, 3072]`; hold out output lengths `[32, 96]` at prompt 512. Report MAPE and max absolute percentage error. Compare to a derived physical scaling alternative.
7. Figures and report generated from CSV data.
8. Crosscheck: manual decode loop vs `generate` ITL at prompt lengths `[256, 1024, 2048]`; target agreement within 3%.
9. Input robustness: real-text vs synthetic prompt at length 512; target timing difference below 2%.
10. Dtype/attention sensitivity; skip by default.
11. Profiler trace/AWQ/vLLM exploration; skip by default.

Budget: approximately 10 GPU-hours. Cut order if needed: Tier 3 (Phase 11), Phase 10, Phase 9, Phase 8. Any skip must be reported with the reason.

## Reporting rules

- Every number in `README.md` and `docs/REPORT.md` must cite a v2 CSV or JSON file produced by committed code.
- Failures, OOMs, cold-cache outliers, and skipped phases are reported.
- No comparison to published tools or papers' measured numbers; cited links are used only for metric definitions and peak-rate constants.
- T4 results are not claimed. Any lower-memory experiment would be labeled memory-capacity emulation, not T4 timing.
