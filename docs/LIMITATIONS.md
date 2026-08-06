# Limitations

- No 14B/T4 results exist yet in this repository state.
- The original target (T4, 16 GB) is unavailable in this environment. The only reachable GPU endpoint (molab) exposes an RTX Pro 6000 (Blackwell, ~96 GB); the study target was changed to `Qwen/Qwen2.5-72B-Instruct-AWQ` to use that memory. Outputs must be labeled with the actual GPU used.
- The local machine has a GeForce GTX 1650 (4 GB) and a CPU-only PyTorch build; it cannot run the target model.
- Model weights and datasets are not bundled; they must be downloaded on the run machine.
- Timing is request-level and phase-level, not kernel-level. The single profiler trace (Phase 6b) is a single-configuration illustration.
- Identical-prompt batching only; not representative of heterogeneous traffic.
- Synthetic inputs; no quality measurements.
- Thermal and shared-GPU variability not controlled.
- Repeats: 10 timed (5 for slowest settings).
