# Limitations

- Hardware: single GPU (NVIDIA RTX Pro 6000 Blackwell, ~96 GB). No multi-GPU or other accelerator results.
- Model: one model (`Qwen/Qwen2.5-32B-Instruct`, bf16). No quantized or other-model comparison.
- Inputs: synthetic random `input_ids`; no shared prefixes, so prefix-reuse / TTFT benefits (e.g., PrefixBench-style) are out of scope.
- Batching: identical prompts only; not representative of heterogeneous traffic or IOL-style retry loops.
- Timing: request-level and phase-level, not kernel-level. The single profiler trace (Phase 6b) is a single-configuration illustration.
- No quality measurements.
- Thermal and shared-GPU variability not controlled.
- Repeats: 5 timed for main latency/batch, 3 timed for the OOM sweep; memory settings have one observation each. OOM boundary sampled only at batch 64/96/128.
- Measured memory growth is ~1.8-2.1x the theoretical KV line; activations vs allocator overhead not separated by these measurements.
- Latency model: linear and quadratic prefill fits plus linear decode fit; prefill models extrapolate poorly to the held-out prompt-1024 case (see `results/summary/latency_model_eval.csv`). Estimated peak FLOPs are config-derived, not measured.
