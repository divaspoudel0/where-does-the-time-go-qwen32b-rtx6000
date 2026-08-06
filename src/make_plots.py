"""Generate summary plots from raw CSVs."""

import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def dry():
    return os.environ.get("DRYRUN", "0") == "1"


def raw(name):
    prefix = "DRYRUN_" if dry() else ""
    return Path("results/raw") / f"{prefix}{name}"


def suf(name):
    prefix = "DRYRUN_" if dry() else ""
    return f"{prefix}{name}"


def read_csv(p):
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def median_by(rows, key, val):
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        if r.get("status") != "ok":
            continue
        try:
            g[int(float(r[key]))].append(float(r[val]))
        except Exception:
            pass
    xs = sorted(g)
    ys = [float(np.median(g[x])) for x in xs]
    los = [float(np.percentile(g[x], 25)) for x in xs]
    his = [float(np.percentile(g[x], 75)) for x in xs]
    return xs, ys, los, his, g


def plot_prefill():
    rows = read_csv(raw("prefill.csv"))
    t1 = [r for r in rows if int(float(r["max_new_tokens"])) == 1]
    xs, ys, los, his, g = median_by(t1, "prompt_len", "T_ms")
    if not xs:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(xs, ys, yerr=[np.array(ys) - np.array(los), np.array(his) - np.array(ys)],
                fmt="o-", capsize=4)
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Prefill time T1 (ms)")
    ax.set_title("Prefill latency vs prompt length")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig(Path("figures") / suf("prefill_vs_prompt.png"), dpi=120)
    plt.close(fig)


def plot_decode():
    rows = read_csv(raw("prefill.csv"))
    t1 = {int(float(r["prompt_len"])): float(r["T_ms"]) for r in rows if r.get("status") == "ok" and int(float(r["max_new_tokens"])) == 1}
    tn_rows = [r for r in rows if r.get("status") == "ok" and int(float(r["max_new_tokens"])) != 1]
    # compute per prompt median decode ms/token
    from collections import defaultdict
    g = defaultdict(list)
    for r in tn_rows:
        plen = int(float(r["prompt_len"]))
        if plen in t1:
            dec = (float(r["T_ms"]) - t1[plen]) / (int(float(r["max_new_tokens"])) - 1)
            g[plen].append(dec)
    xs = sorted(g)
    ys = [float(np.median(g[x])) for x in xs]
    los = [float(np.percentile(g[x], 25)) for x in xs]
    his = [float(np.percentile(g[x], 75)) for x in xs]
    if not xs:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(xs, ys, yerr=[np.array(ys) - np.array(los), np.array(his) - np.array(ys)],
                fmt="s-", capsize=4)
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Decode (ms per new token)")
    ax.set_title("Decode latency vs context length")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig(Path("figures") / suf("decode_vs_context.png"), dpi=120)
    plt.close(fig)


def plot_memory():
    rows = read_csv(raw("memory.csv"))
    if not rows:
        return
    from collections import defaultdict
    # prefill phase
    pre = defaultdict(list)
    for r in rows:
        if r.get("status") != "ok" or r.get("phase") != "prefill":
            continue
        pre[int(float(r["prompt_len"]))].append(float(r["kv_growth_bytes"]))
    xs = sorted(pre)
    ys = [float(np.median(pre[x])) / (1024 * 1024) for x in xs]
    # theoretical line
    # read kv per token from first row theoretical? compute from m0? use 192 KiB default but better read config
    try:
        import json
        # try to read model config not available; use env? We'll compute 2*layers*kvheads*headdim*2
        theory_per_tok = 2 * 48 * 8 * 128 * 2  # Qwen2.5-14B approx
    except Exception:
        theory_per_tok = 196608
    theory = [theory_per_tok * x / (1024 * 1024) for x in xs]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, ys, "o-", label="measured growth (MiB)")
    ax.plot(xs, theory, "--", label="theoretical KV (MiB)")
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Memory (MiB)")
    ax.set_title("Memory vs context length")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig(Path("figures") / suf("memory_vs_context.png"), dpi=120)
    plt.close(fig)


def plot_batch():
    rows = read_csv(raw("batch.csv"))
    if not rows:
        return
    # throughput and memory vs batch, per prompt len
    from collections import defaultdict
    for plen in sorted(set(int(float(r["prompt_len"])) for r in rows if r.get("status") == "ok")):
        bs_set = sorted(set(int(float(r["batch_size"])) for r in rows if r.get("status") == "ok" and int(float(r["prompt_len"])) == plen))
        thr_med = []
        mem_med = []
        for bs in bs_set:
            thr = [float(r["throughput_tok_s"]) for r in rows if r.get("status") == "ok" and int(float(r["prompt_len"])) == plen and int(float(r["batch_size"])) == bs]
            mem = [float(r["peak_allocated_bytes"]) for r in rows if r.get("status") == "ok" and int(float(r["prompt_len"])) == plen and int(float(r["batch_size"])) == bs]
            thr_med.append(float(np.median(thr)) if thr else float("nan"))
            mem_med.append(float(np.median(mem)) / (1024 * 1024) if mem else float("nan"))
        fig, ax1 = plt.subplots(figsize=(7, 4.5))
        ax1.plot(bs_set, thr_med, "o-", color="tab:blue", label="throughput (tok/s)")
        ax1.set_xlabel("Batch size")
        ax1.set_ylabel("Throughput (generated tok/s)", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(bs_set, mem_med, "s--", color="tab:red", label="peak mem (MiB)")
        ax2.set_ylabel("Peak allocated (MiB)", color="tab:red")
        ax1.set_title(f"Batch scaling (prompt={plen})")
        ax1.grid(True, alpha=0.3)
        fig.tight_layout()
        Path("figures").mkdir(exist_ok=True)
        fig.savefig(Path("figures") / suf(f"batch_plen{plen}.png"), dpi=120)
        plt.close(fig)


def plot_pred_vs_measured():
    p = Path("results/summary") / suf("latency_model_eval.csv")
    rows = read_csv(p)
    if not rows:
        return
    xs = [float(r["actual_decode_ms"]) for r in rows if "actual_decode_ms" in r and r.get("actual_decode_ms")]
    ys = [float(r["pred_decode_ms"]) for r in rows if "pred_decode_ms" in r and r.get("pred_decode_ms")]
    if not xs:
        return
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(xs, ys)
    mn, mx = min(xs + ys), max(xs + ys)
    ax.plot([mn, mx], [mn, mx], "k--")
    ax.set_xlabel("Measured decode ms/token")
    ax.set_ylabel("Predicted decode ms/token")
    ax.set_title("Predicted vs measured")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig(Path("figures") / suf("pred_vs_measured.png"), dpi=120)
    plt.close(fig)


def main():
    Path("figures").mkdir(exist_ok=True)
    plot_prefill()
    plot_decode()
    plot_memory()
    plot_batch()
    plot_pred_vs_measured()
    print("plots done")


if __name__ == "__main__":
    main()
