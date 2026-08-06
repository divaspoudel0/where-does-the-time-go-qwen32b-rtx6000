"""Aggregate raw trial CSVs into summary tables with bootstrap CIs."""

import csv, json, os, statistics
from pathlib import Path
from collections import defaultdict

import numpy as np

from src import timing


def read(name):
    p = Path("results/raw") / name
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def agg_trials(rows, key_field, value_field, status_field="status"):
    g = defaultdict(list)
    for r in rows:
        if r.get(status_field) != "ok":
            continue
        try:
            g[r[key_field]].append(float(r[value_field]))
        except Exception:
            pass
    out = []
    for k, vals in sorted(g.items(), key=lambda x: float(x[0])):
        med, (lo, hi) = timing.bootstrap_ci_median(vals)
        s = sorted(vals)
        n = len(s)
        q1 = s[n // 4] if n >= 4 else s[0]
        q3 = s[(3 * n) // 4] if n >= 4 else s[-1]
        out.append({"setting": k, "n": n, "median": med, "min": s[0],
                    "max": s[-1], "iqr": q3 - q1, "ci_lo": lo, "ci_hi": hi})
    return out


def write_summary(name, rows, fieldnames):
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    with (Path("results/summary") / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    # Prefill summary: T1 per prompt length
    rows = read("prefill.csv")
    t1_rows = [r for r in rows if int(float(r["max_new_tokens"])) == 1]
    agg = agg_trials(t1_rows, "prompt_len", "T_ms")
    write_summary("prefill_summary.csv", agg,
                  ["setting", "n", "median", "min", "max", "iqr", "ci_lo", "ci_hi"])

    # Decode summary: ms/token per prompt length
    dec_map = defaultdict(list)
    t1_med = {a["setting"]: a["median"] for a in agg}
    tn_rows = [r for r in rows if int(float(r["max_new_tokens"])) != 1 and r["status"] == "ok"]
    from collections import defaultdict as dd
    tn_by = dd(lambda: dd(list))
    for r in tn_rows:
        pl = r["prompt_len"]
        mn = int(float(r["max_new_tokens"]))
        tn_by[pl][mn].append(float(r["T_ms"]))
    dec_rows = []
    for pl in sorted(tn_by, key=float):
        ts = tn_by[pl].get(129, [])
        if not ts or pl not in t1_med:
            continue
        vals = [(t - t1_med[pl]) / 128.0 for t in ts]
        med, (lo, hi) = timing.bootstrap_ci_median(vals)
        s = sorted(vals)
        n = len(s)
        q1 = s[n // 4] if n >= 4 else s[0]
        q3 = s[(3 * n) // 4] if n >= 4 else s[-1]
        dec_rows.append({"setting": pl, "n": n, "median": med, "min": s[0],
                         "max": s[-1], "iqr": q3 - q1, "ci_lo": lo, "ci_hi": hi})
    write_summary("decode_summary.csv", dec_rows,
                  ["setting", "n", "median", "min", "max", "iqr", "ci_lo", "ci_hi"])

    # Memory summary
    mrows = read("memory.csv")
    mem_rows = []
    for pl in sorted(set(r["prompt_len"] for r in mrows if r["status"] == "ok"), key=float):
        for phase in ["prefill", "decode"]:
            vals = [float(r["kv_growth_bytes"]) for r in mrows
                    if r["status"] == "ok" and r["prompt_len"] == pl and r["phase"] == phase]
            if not vals:
                continue
            med, (lo, hi) = timing.bootstrap_ci_median(vals)
            s = sorted(vals)
            n = len(s)
            th = [float(r["theoretical_kv_bytes"]) for r in mrows
                  if r["status"] == "ok" and r["prompt_len"] == pl and r["phase"] == phase][0]
            mem_rows.append({"prompt_len": pl, "phase": phase, "n": n, "median_growth_bytes": med,
                            "min": s[0], "max": s[-1], "ci_lo": lo, "ci_hi": hi,
                            "theoretical_bytes": th})
    write_summary("memory_summary.csv", mem_rows,
                  ["prompt_len", "phase", "n", "median_growth_bytes", "min", "max", "ci_lo", "ci_hi", "theoretical_bytes"])

    # Batch summary
    brows = read("batch.csv")
    batch_rows = []
    for pl in sorted(set(r["prompt_len"] for r in brows if r["status"] == "ok"), key=float):
        for bs in sorted(set(int(r["batch_size"]) for r in brows if r["status"] == "ok" and r["prompt_len"] == pl)):
            vals = [float(r["throughput_tok_s"]) for r in brows
                    if r["status"] == "ok" and r["prompt_len"] == pl and int(r["batch_size"]) == bs]
            if not vals:
                continue
            med, (lo, hi) = timing.bootstrap_ci_median(vals)
            mems = [float(r["peak_allocated_bytes"]) for r in brows
                    if r["status"] == "ok" and r["prompt_len"] == pl and int(r["batch_size"]) == bs]
            batch_rows.append({"prompt_len": pl, "batch_size": bs, "n": len(vals),
                              "median_throughput": med, "ci_lo": lo, "ci_hi": hi,
                              "median_peak_bytes": statistics.median(mems)})
    write_summary("batch_summary.csv", batch_rows,
                  ["prompt_len", "batch_size", "n", "median_throughput", "ci_lo", "ci_hi", "median_peak_bytes"])

    limit_rows = read("batch_limit.csv")
    limit_out = []
    groups = sorted(set((r["prompt_len"], r["batch_size"]) for r in limit_rows),
                    key=lambda x: (float(x[0]), int(x[1])))
    for pl, bs in groups:
        rows = [r for r in limit_rows if r["prompt_len"] == pl and r["batch_size"] == bs]
        ok = [r for r in rows if r["status"] == "ok"]
        oom = [r for r in rows if r["status"] == "oom"]
        vals = [float(r["throughput_tok_s"]) for r in ok]
        mems = [float(r["peak_allocated_bytes"]) for r in ok]
        med = statistics.median(vals) if vals else None
        limit_out.append({"prompt_len": pl, "batch_size": bs, "n_ok": len(ok), "n_oom": len(oom),
                          "status": "oom" if oom and not ok else "ok",
                          "median_throughput": med, "median_peak_bytes": statistics.median(mems) if mems else None})
    write_summary("batch_limit_summary.csv", limit_out,
                  ["prompt_len", "batch_size", "n_ok", "n_oom", "status", "median_throughput", "median_peak_bytes"])
    print("summaries written")


if __name__ == "__main__":
    main()
