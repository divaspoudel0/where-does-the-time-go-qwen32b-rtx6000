# Related work

- Recasens et al., "Mind the Memory Gap: Unveiling GPU Bottlenecks in Large-Batch LLM Inference", IEEE Cloud 2025 (DOI 10.1109/cloud67622.2025.00036). Large-batch inference remains memory-bound (DRAM bandwidth). Hypothesis consistent with our flat decode latency, but not confirmed by our measurements.
- Siavashi et al., "Dissecting GPU Utilization for LLM Inference on Nvidia Hopper" (arXiv 2609.12923). Kernel-level utilization; out of scope for request-level timing.
- Shewale et al., "PrefixBench-H100" (arXiv 2609.19657). Prefix reuse and TTFT; out of scope (synthetic random inputs).
- Jin et al., "LLMVisor" (arXiv 2608.08382). Roofline-guided latency attribution; our model is a simpler linear variant.
- Compositional performance modeling of LLM inference clusters (arXiv 2610.15366).
