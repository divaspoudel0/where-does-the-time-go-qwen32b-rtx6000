# Run log

## Setup

- Branch `v2` created from `5513b1d`; Phase 0 audit committed as `d4f8b3a`.
- Clean harness committed as `497d9e4`.
- Provenance patch committed as `17ab5a6`.
- Model cache was already present at `/home/marimo/.cache/huggingface/hub/models--Qwen--Qwen2.5-32B-Instruct`.
- Code snapshot staged at `/marimo/study/v2` from `git archive HEAD`.
- `accelerate==1.16.0` and `pytest==9.2.0` were installed on molab from `requirements.txt`.
- Staged runs used `RUN_ID=v2-20261129` and `GIT_COMMIT=17ab5a617d44c7b45f69569456829630be022a84`.

## Smoke test

```text
VERSIONS 2.11.0+cu130 5.20.1 1.16.0
LOAD_S 8.8 DEVICE cuda:0 ATTN sdpa
GENERATE 64.49 58.25 239.25
MANUAL 62.77 57.88 CACHE_BYTES 9175040 KV_PER_TOK 262144
```

The first smoke attempt failed because `accelerate` was missing. After installation, a cached `is_accelerate_available()` check in the long-lived kernel required a cache clear; fresh subprocesses used by the final run were unaffected.

## Failed/aborted attempts

1. First latency launch hit CUDA OOM because the smoke-test kernel still held the 32B model. GPU state was cleared explicitly; no process kill was used. Free memory before relaunch: 94.27 GiB.
2. A foreground grouped run was interrupted by the remote execution timeout during the latency phase. Partial CSVs from that attempt were deleted before the final run.
3. First final-attempt launch found that restaging had removed `results/`; launcher was corrected to recreate output directories.
4. Initial staged rows recorded `git_commit="unknown"` because the snapshot has no `.git`. The run was gracefully stopped via process-group SIGTERM, provenance was patched, code was restaged, and the final run was relaunched.

## Final run

Command effectively executed on molab:

```bash
cd /marimo/study/v2
RUN_ID=v2-20261129 GIT_COMMIT=17ab5a617d44c7b45f69569456829630be022a84 \
PYBIN=<kernel-python> bash scripts/run_all.sh
```

Phases completed:

- `env_probe`
- `latency`
- `memory`
- `batch`
- `latency_model`
- `crosscheck`
- `input_robustness`
- `summarize`
- `figures` initially failed; repaired locally after download.

Final run log: `results/logs/run_all.log`. Outer launcher log: `results/logs/run_all_outer.log`. Failure list at download time: `results/logs/failures.txt` contained `figures`.

## Figure repair

- `figures/orx_figstyle.py` had been written as UTF-16 by PowerShell redirection, producing null bytes.
- It was rewritten as UTF-8 and `python -m py_compile figures/orx_figstyle.py` passed.
- `figures/make_figures.py` was corrected to pass `band()` runs with shape `(repeats, points)` and to avoid `ErrorbarContainer` direct labels.
- All five figures were regenerated locally from downloaded `results/raw/*.csv`; figure audit reported clean for every figure.

## Result transfer

- `results/` was downloaded as a zip from `/marimo/study/v2/results` and extracted into the worktree.
- 21 files were transferred, including raw CSVs, summary CSVs/JSON, environment data, and logs.

## Deviations from protocol

- Crosscheck 2048 OOMed in 5/5 repeats; no substitute measurement was generated.
- Batch 1024 bs64 OOMed in 5/5 repeats; bisection to bs60 remained within the prespecified factor-4 boundary rule.
- Input robustness failed its prespecified 2% agreement threshold; the result is reported, not hidden.
- Profiler/top-op decomposition and memory-capacity emulation were skipped under the budget cut order.

## Local verification

```text
python -m compileall -q llmprof
python -m pytest -q tests
```

Result: 9 passed, 2 warnings.
