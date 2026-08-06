# Methodology — v2

## Harness

The active package is `llmprof`. `scripts/run_all.sh` is the single entry point. Every measurement script writes one row per trial directly to `results/raw/` and includes git commit, model ID, dtype, attention implementation, library versions, and run ID.

## Timing

- `llmprof.timing.warm_up` performs at least 3 untimed calls for each new shape.
- `llmprof.timing.time_call` records CUDA events around the callable and calls `torch.cuda.synchronize()` before reading elapsed time.
- CPU fallback uses `time.perf_counter()`.
- Repeats are interleaved by repeat index across configurations.

## Metrics

- TTFT is `generate(max_new_tokens=1)` elapsed time.
- ITL/TPOT is `(T_N - TTFT)/(N - 1)`.
- Batch throughput is generated tokens divided by elapsed request time.
- Exact KV bytes are computed from all key and value tensors in the returned cache object.
- Residual bytes and allocator gap are defined in `docs/PREREG.md`; residual is not an activation measurement.

## Environment and state

`scripts/probe_env.py` records GPU name/edition, driver, CUDA versions, Python/library versions, and `nvidia-smi` memory. Each trial records SM clock, memory clock, temperature, power draw, throttle reasons, and other GPU processes through pynvml.

## Statistics

Medians, IQRs, min, and max are computed from all valid raw rows. Flagged rows above 3x the setting median are retained and shown in both all-trial and non-suspect summaries. No bootstrap confidence intervals are reported.

## Memory

`M0` is allocated GPU memory after model load. For each prompt length the harness records prefill cache bytes and cache bytes after 8 decode steps, plus peak allocated and reserved memory. No kernel-level or hardware-counter attribution is claimed.

## Model fitting

The latency model is fitted only on training prompt lengths; held-out prompt lengths and output lengths are measured after the fit is frozen. MAPE and maximum absolute percentage error are reported from the held-out CSV.

## Reproduction

Install dependencies from `requirements.txt`, then run `bash scripts/run_all.sh` on a CUDA host with the model already available or downloadable. Model weights are not stored in this repository.
