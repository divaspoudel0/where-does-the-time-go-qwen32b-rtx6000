import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.ticker as ticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from orx_figstyle import BASELINE, PALETTE, TEXT, band, figure, label_ends, save, use_style


def load(name):
    path = ROOT / "results" / "raw" / name
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def numeric(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def grouped_values(rows, field):
    result = defaultdict(list)
    for row in rows:
        value = numeric(row.get(field))
        if row.get("status") == "ok" and np.isfinite(value):
            result[int(row["prompt_len"])].append(value)
    return result


def latency_figure(field, ylabel, stem):
    rows = load("latency.csv")
    values = grouped_values(rows, field)
    if len(values) < 2:
        return
    xs = np.array(sorted(values), dtype=float)
    runs = np.array([values[int(x)] for x in xs], dtype=float).T
    use_style()
    fig, ax = figure(width=TEXT, ratio=0.62)
    line = band(ax, xs, runs, label=f"n={runs.shape[0]}")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlabel("Prompt length (tokens, log scale)")
    ax.set_ylabel(ylabel)
    label_ends(ax, [line], ["measured"])
    save(fig, str(ROOT / "figures" / stem))


def batch_figure():
    rows = load("batch.csv")
    grouped = defaultdict(list)
    for row in rows:
        if row.get("status") == "ok":
            grouped[(int(row["prompt_len"]), int(row["batch_size"]))].append(numeric(row["throughput_tok_s"]))
    if not grouped:
        return
    use_style()
    fig, ax = figure(width=TEXT, ratio=0.62)
    lines, labels = [], []
    for color, prompt_len in zip((PALETTE["blue"], PALETTE["orange"]), (512, 1024)):
        sizes = sorted({batch for plen, batch in grouped if plen == prompt_len})
        medians = [np.median(grouped[(prompt_len, size)]) for size in sizes]
        lows = [min(grouped[(prompt_len, size)]) for size in sizes]
        highs = [max(grouped[(prompt_len, size)]) for size in sizes]
        line, = ax.plot(sizes, medians, marker="o", color=color)
        ax.fill_between(sizes, lows, highs, color=color, alpha=0.18, linewidth=0)
        lines.append(line)
        labels.append(f"prompt {prompt_len}")
    ax.set_xlabel("Batch size (sequences)")
    ax.set_ylabel("System throughput (generated tokens/s)")
    label_ends(ax, lines, labels)
    save(fig, str(ROOT / "figures" / "batch_throughput"))


def memory_figure():
    rows = load("memory.csv")
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get("status") == "ok":
            grouped[int(row["prompt_len"])]["prefill"].append(numeric(row["kv_bytes_prefill"]) / 2**20)
            grouped[int(row["prompt_len"])]["decode"].append(numeric(row["kv_bytes_decode"]) / 2**20)
    if not grouped:
        return
    use_style()
    fig, ax = figure(width=TEXT, ratio=0.62)
    xs = np.array(sorted(grouped), dtype=float)
    lines, labels = [], []
    for key, color in (("decode", PALETTE["blue"]), ("prefill", PALETTE["orange"])):
        medians = [np.median([value for value in grouped[int(x)][key] if np.isfinite(value)]) for x in xs]
        line, = ax.plot(xs, medians, marker="o", color=color)
        lines.append(line)
        labels.append(key)
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Exact KV cache (MiB)")
    label_ends(ax, lines, labels)
    save(fig, str(ROOT / "figures" / "kv_cache"))


def heldout_figure():
    rows = load("latency_model_eval.csv")
    valid = [row for row in rows if row.get("status") == "ok"]
    if not valid:
        return
    use_style()
    fig, ax = figure(width=TEXT, ratio=0.62)
    measured = [numeric(row["actual_ttft_ms"]) for row in valid]
    predicted = [numeric(row["pred_ttft_linear_ms"]) for row in valid]
    ax.scatter(measured, predicted, color=PALETTE["blue"], label="TTFT linear")
    measured_itl = [numeric(row["actual_itl_ms"]) for row in valid]
    predicted_itl = [numeric(row["pred_itl_ms"]) for row in valid]
    ax.scatter(measured_itl, predicted_itl, color=PALETTE["orange"], label="ITL linear")
    limits = [
        min(measured + predicted + measured_itl + predicted_itl),
        max(measured + predicted + measured_itl + predicted_itl),
    ]
    ax.plot(limits, limits, color=BASELINE, linestyle="--")
    ax.set_xlabel("Measured (ms)")
    ax.set_ylabel("Predicted (ms)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, str(ROOT / "figures" / "pred_vs_measured"))


def main():
    latency_figure("ttft_ms", "TTFT (ms)", "ttft_vs_prompt")
    latency_figure("itl_ms_per_token", "ITL / TPOT (ms per token)", "itl_vs_context")
    batch_figure()
    memory_figure()
    heldout_figure()


if __name__ == "__main__":
    main()
