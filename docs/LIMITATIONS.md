# Limitations — v2

- One model, one dtype, one GPU edition, and one attention implementation are measured by default.
- Inputs are synthetic token IDs with exact lengths; real-text robustness is a separate small check.
- Batch workloads use identical prompts, not heterogeneous traffic or a retry loop.
- Timing is request-level, not kernel-level. No hardware counters are collected.
- Exact KV bytes come from cache tensors; the residual after subtracting cache and `M0` from peak allocated memory is not a direct activation measurement.
- Bandwidth and GEMM comparisons use published peak rates and derived bytes/FLOPs; they do not prove the bottleneck.
- Held-out evaluation uses fixed prompt/output lengths and a simple linear/quadratic model.
- Thermal, shared-GPU, and driver-scheduling variation are recorded per trial but not fully controlled.
- OOM boundaries are sampled by bisection to within a factor of 4, not exhaustively.
- No answer-quality or end-user SLO claims are made.
