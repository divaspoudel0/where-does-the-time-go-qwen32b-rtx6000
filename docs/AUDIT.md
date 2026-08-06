# Phase 0 Audit — v1 study

Date: 2026-11-29  
Branch: `v2` (created from `5513b1d`)  
Scope: verify the seven suspected defects before changing any v1 code or results.

## Verdict

All seven suspected defects are confirmed. The v1 raw files are preserved for transparency, but v1 numbers must not be reused as v2 results. The v2 rewrite must replace the harness, documentation, and provenance before any new measurement.

## Findings

| ID | Status | Evidence | Why it matters | Required fix |
|---|---|---|---|---|
| D1 | Confirmed | `requirements.txt:1-7` pins `torch==2.11.0+cu130`, `transformers==5.20.1`, etc.; `pyproject.toml:1-69` is the inherited `nanochat` project with `torch==2.9.1`, CPU/CUDA 12.8 indexes, and extra training dependencies; `LICENSE:3` is Karpathy-only; 37/96 tracked files are under inherited `nanochat/`, `tasks/`, `runs/`, `dev/`, and nanochat scripts/tests. | Fresh-clone dependency resolution is ambiguous and the repo is not a self-contained study. | Make `requirements.txt` the single dependency source; remove inherited project files; rewrite LICENSE and README; rename package as needed. |
| D2 | Confirmed | `src/fit_latency_model.py:62-86` times each new configuration immediately with no warm-up; `src/run_crosscheck.py:29-69` also times immediately. `src/timing.py:13-26` provides a timer but no per-shape warm-up helper. | Cold-cache, allocator, and autotuning effects can contaminate first trials, especially for new prompt/output shapes. | Implement one `src/timing.py` helper with at least 3 untimed warm-up calls per configuration and use it from every measurement script. |
| D3 | Confirmed | `results/summary/latency_model_eval.csv:2` records `actual_prefill_ms=854.85` for held-out prompt 1024 while `results/summary/prefill_summary.csv:5` median at 1024 is `216.22`; `results/raw/crosscheck.csv:2` records `generate_T1_ms=686.60` at prompt 256 while `results/summary/prefill_summary.csv:3` median at 256 is `82.92`. | The two anomalies are ~4-8x normal values and were not flagged or explained; they undermine the held-out error and cross-check conclusions. | Keep raw v1 rows archived with a warning; rerun v2 with warm-up, outlier flags, repeat-level provenance, and no silent exclusion. |
| D4 | Confirmed | `src/fit_latency_model.py:194-214` computes a deterministic cap loop and writes `results/summary/sim.json`; `sim.json:1-15` reports `model_within_budget=true` after reducing caps. `simulate()` is never executed as requests end-to-end. | “Within budget” is a property of the chosen cap loop, not an empirical scheduling result. | Either remove the simulation from headline claims or relabel it explicitly as a model-only illustration with no execution evidence. |
| D5 | Confirmed | `src/bench_memory.py:26-31` derives theoretical KV bytes from config; `src/bench_memory.py:78-98` compares `torch.cuda.max_memory_allocated()` during full `generate()` to `kv_per_tok * prompt_len`; `src/bench_memory.py:51` states one trial per setting; `results/summary/memory_summary.csv:2-13` has `n=1`. | Peak allocated memory during `generate()` includes transient and allocator effects; comparing it to prompt-only theoretical KV bytes with one trial cannot separate cache, activations, and allocator overhead. | Read cache tensors directly for exact KV bytes, measure at least 5 repeats, and split cache / activation-overhead / allocator-overhead with explicit formulas and caveats. |
| D6 | Confirmed | `docs/PLAN.md:1` title says `Qwen2.5-72B-AWQ`; `docs/PLAN.md:21` exports that model ID; `src/load_model.py:1` is AWQ-oriented; `src/load_model.py:17-27` has a stale T4 note, `trust_remote_code=True`, and ad-hoc `AwqConfig`. | Documentation and loader disagree with the measured bf16 32B configuration; unused quantization paths invite unsupported claims. | Delete/archive `docs/PLAN.md`; rewrite loader with explicit dtype, attention implementation, no `trust_remote_code` unless justified, and no dead AWQ branch. |
| D7 | Confirmed | `src/timing.py:29-49` bootstraps a median from n values with n resamples; `results/summary/prefill_summary.csv:2-7` and `decode_summary.csv:2-7` show `ci_lo == min` and `ci_hi == max` for all n=5 settings. | With n=5 the reported “95% bootstrap CI” collapses to the observed range and overstates precision. | Increase repeats to >=10 where practical; report all-trial median/IQR/min/max and label any bootstrap interval with n and method, or omit CI when it is just the range. |

## Link verification

- NVIDIA “LLM Inference Benchmarking: Fundamental Concepts” was retrieved and confirms TTFT definition and `ITL = (e2e_latency - TTFT) / (Total_output_tokens - 1)`: `https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts`.
- arXiv `2605.24217` was retrieved: “Identifying and Mitigating Systemic Measurement Bias in Production LLM Inference Benchmarks,” submitted 2026-05-22, revised 2026-05-26. It concerns client-side queuing/GIL bias and is not a source for local GPU timing numbers: `https://arxiv.org/abs/2605.24217`.
- NVIDIA/PNY datasheets confirm RTX PRO 6000 Blackwell Server Edition bandwidth 1597 GB/s and Workstation Edition 1792 GB/s: `https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/` and `https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/rtx-pro-6000-blackwell-workstation-edition/workstation-blackwell-rtx-pro-6000-workstation-edition-nvidia-us-3519208-web.pdf`. The v2 report must identify the actual GPU edition from `nvidia-smi` before using either bandwidth value.

## Constraints carried into v2

- Do not publish or push; work locally on `v2`.
- Archive v1 raw data with a README describing known artifacts; do not edit or delete raw v1 rows.
- Pre-register metrics, repeats, interleaving, and outlier policy before running v2.
- Never claim T4 timings; any lower-memory emulation must be labeled as memory-capacity emulation only.
- Keep model weights and credentials out of Git; weights are regenerated/downloaded on the execution host when needed.
