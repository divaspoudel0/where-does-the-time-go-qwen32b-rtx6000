# Methodology

## Stack
- Hugging Face Transformers with the model's native loading path.
- `torch_dtype=bfloat16` (RTX Pro 6000 supports bf16; override with `TORCH_DTYPE`).
- The reported run used the Transformers default attention implementation; no quantization was used in the reported results.

## Model
- `Qwen/Qwen2.5-32B-Instruct` (default; override with `MODEL_ID`).
- Layer count, KV head count, head dim read from `config.json` at runtime for theoretical KV.

## Inputs
- Synthetic `input_ids` of exact length, sampled from the vocabulary with a fixed seed, excluding special tokens. Realized token count verified to equal requested length.
- Content does not change compute for a dense transformer; random IDs are acceptable.

## Decoding
- Greedy (`do_sample=False`), `use_cache=True`.
- Output length forced via `min_new_tokens == max_new_tokens`.

## Prefill / decode separation
- `T1` = time of `generate(max_new_tokens=1)` (prefill + one token).
- `TN` = time of `generate(max_new_tokens=N)`.
- Prefill reported as `T1`; decode per token = `(TN - T1) / (N - 1)`.
- Cross-checked on >=3 prompt lengths with a manual forward loop (prefill forward + per-step decode with KV cache). Gap reported.

## Timing
- CUDA events with `torch.cuda.synchronize()` around timed regions. No async launches timed.

## Memory
- `torch.cuda.reset_peak_memory_stats()` before each trial.
- Record `max_memory_allocated`, `max_memory_reserved`, and pynvml used memory.
- `M0` = allocated memory after model load, before any generation.
- `KV growth = peak - M0`.

## Theoretical KV
- `2 * num_layers * num_key_value_heads * head_dim * bytes_per_element` per token.

## Repeats
- 1 warm-up run discarded, then 5 timed repeats for the main latency and batch studies.
- The OOM-boundary sweep used 1 warm-up and 3 timed repeats at each tested batch size; OOM rows are retained.
- Memory settings were measured once each; no repeat-level CI is claimed for them.
- Report median, min, max, IQR, and 95% bootstrap CI of median (10,000 resamples, fixed seed).

## Isolation
- Each experiment script runs in a fresh process; `gc.collect()` + `torch.cuda.empty_cache()` between settings.
- The reported run set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Resumability
- One CSV row per trial appended immediately. On restart, completed (prompt_len, repeat, max_new_tokens) rows are skipped.

## OOM handling
- `torch.cuda.OutOfMemoryError` caught, recorded as `status=oom`, cache cleared, continue.

## Batch study
- Identical prompts, parallel sequences (not an IOL-style retry loop).
- The OOM-boundary sweep reused the same harness with `BATCH_CSV_NAME=batch_limit.csv` and batch sizes 64/96/128.

## Limitations
- See `docs/LIMITATIONS.md`.
