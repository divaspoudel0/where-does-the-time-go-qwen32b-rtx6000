# Plan: where-does-the-time-go (Qwen2.5-72B-AWQ on RTX Pro 6000)

## Target
- GPU: NVIDIA RTX Pro 6000 Blackwell (~96 GB).
- Model: Qwen/Qwen2.5-72B-Instruct-AWQ (override via MODEL_ID).
- Dtype: bfloat16 (override via TORCH_DTYPE).

## Phases
1. Harness + sanity: env report, load model, M0.
2. Prefill latency vs prompt length: 128,256,512,1024,2048,4096,8192; until OOM.
3. Decode latency: same lengths, 128 new tokens (max_new_tokens=129); manual cross-check on 3 lengths.
4. Memory vs context: peak allocated/reserved after prefill and decode; KV growth vs theoretical.
5. Batch scaling: prompt 512 and 1024; batch 1,2,4,8,16,32 until OOM; 128 new tokens.
6. Latency model: fit prefill (linear in prompt len) and decode ms/token (linear in context); hold out 2 prompt lengths and 2 output lengths; report error. Optional profiler trace + time-budget sim.
7. Optional vLLM throughput (only if installs cleanly).
8. Plots + README + handoff.

## Run command (molab)
```
export DRYRUN=0
export MODEL_ID=Qwen/Qwen2.5-72B-Instruct-AWQ
export TORCH_DTYPE=bfloat16
export REPEATS=10
export WARMUP=3
bash scripts/run_all.sh
```
Expected runtime: up to ~3 hours of GPU time.

## Execution environment
- Must run on molab RTX Pro 6000. Cannot run on this device.
