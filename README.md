# Where Does the Time Go?

v2 profiling harness for single-GPU LLM inference latency, memory, and batch scaling. The measured stack is `Qwen/Qwen2.5-32B-Instruct`, `bfloat16`, `sdpa`, on an NVIDIA RTX PRO 6000 Blackwell Server Edition.

## What is here

- `llmprof/`: reproducible measurement code with per-row provenance.
- `scripts/run_all.sh`: one-command run for all phases.
- `figures/`: publication figures generated from `results/raw/*.csv`.
- `results/`: raw measurements, summaries, and logs from run `v2-20261129`.
- `docs/PREREG.md`, `docs/METHODOLOGY.md`, `docs/LIMITATIONS.md`: frozen protocol and methods.
- `docs/REPORT.md`: full v2 report and audit handoff.
- `archive_v1/`: old code/results/figures, preserved only as audit evidence.

## Headline results

| Result | Source |
| --- | --- |
| TTFT 72.14 → 836.12 ms for 128 → 4096 tokens | `results/summary/latency_summary.csv` |
| ITL 58.71 → 61.05 ms/token over the same range | `results/summary/latency_summary.csv` |
| Batch throughput up to 353.46 tok/s at 512 tokens, bs 64 | `results/summary/batch_summary.csv` |
| Largest successful 1024-token batch: 60; bs 64 OOM 5/5 | `results/summary/batch_boundary.csv` |
| Exact KV cache 32 MiB → 1024 MiB prefill | `results/raw/memory.csv` |
| Generate/manual ITL gap 0.85–1.05% at 256/1024 | `results/summary/crosscheck_summary.csv` |

![TTFT versus prompt length](figures/ttft_vs_prompt.svg)

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests
RUN_ID=my-run GIT_COMMIT=$(git rev-parse HEAD) bash scripts/run_all.sh
python figures/make_figures.py
```

## Caveats

- No T4 timing is included or claimed.
- No published comparison numbers are used.
- All numbers for this study come from v2 CSVs in `results/`; v1 files live in `archive_v1/` only.
- Ceilings are simplified upper-bound estimates, not kernel-level attribution.

See `docs/REPORT.md` for the complete audit, failures, and supported conclusions.
