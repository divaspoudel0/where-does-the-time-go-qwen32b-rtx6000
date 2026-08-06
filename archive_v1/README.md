# Archived v1 study

This directory preserves the original v1 study unchanged for transparency. Do not use any v1 number as a v2 result.

Known v1 artifacts:

- No per-shape warm-up in `docs/METHODOLOGY.md` or the original harness.
- `results/raw/crosscheck.csv` has `generate_T1_ms=686.60` at prompt 256.
- `results/summary/latency_model_eval.csv` has `actual_prefill_ms=854.85` at prompt 1024.
- `results/summary/sim.json` is a deterministic cap-loop calculation, not an executed request simulation.
- Memory used peak allocated memory during `generate()` and compared it to prompt-only theoretical KV bytes with one trial per setting.
- `docs/PLAN.md` still names a 72B-AWQ model and stale repeat settings.
- The n=5 “95% bootstrap CIs” collapse to the observed min/max range.

See `../docs/AUDIT.md` for the full Phase 0 audit.
