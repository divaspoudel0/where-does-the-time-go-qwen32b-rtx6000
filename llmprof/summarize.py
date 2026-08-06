import json
import statistics
from collections import defaultdict

import numpy as np

from . import ceilings, config, io, stats


def numeric(value):
    try:
        result = float(value)
        return result
    except (TypeError, ValueError):
        return None


def group(rows, keyfunc):
    result = defaultdict(list)
    for row in rows:
        result[keyfunc(row)].append(row)
    return result


def summary_row(values):
    result = stats.summarize(values)
    return {
        key: result[key] for key in (
            "n", "median", "iqr", "min", "max", "n_flagged", "n_non_suspect",
            "median_non_suspect", "iqr_non_suspect", "max_non_suspect",
        )
    }


def latency_summary():
    rows = io.read_csv("latency.csv")
    grouped = group(rows, lambda row: (int(row["prompt_len"]), int(row["new_tokens"])))
    out = []
    for (prompt_len, new_tokens), group_rows in sorted(grouped.items()):
        ok = [row for row in group_rows if row.get("status") == "ok"]
        ttft = [numeric(row["ttft_ms"]) for row in ok if numeric(row["ttft_ms"]) is not None]
        itl = [numeric(row["itl_ms_per_token"]) for row in ok if numeric(row["itl_ms_per_token"]) is not None]
        ttft_stats = summary_row(ttft)
        itl_stats = summary_row(itl)
        out.append({
            "prompt_len": prompt_len,
            "new_tokens": new_tokens,
            "n_ok": len(ok),
            "n_oom": sum(row.get("status") == "oom" for row in group_rows),
            "ttft_median": ttft_stats["median"],
            "ttft_iqr": ttft_stats["iqr"],
            "ttft_min": ttft_stats["min"],
            "ttft_max": ttft_stats["max"],
            "ttft_n_flagged": ttft_stats["n_flagged"],
            "ttft_median_non_suspect": ttft_stats["median_non_suspect"],
            "itl_median": itl_stats["median"],
            "itl_iqr": itl_stats["iqr"],
            "itl_min": itl_stats["min"],
            "itl_max": itl_stats["max"],
            "itl_n_flagged": itl_stats["n_flagged"],
            "itl_median_non_suspect": itl_stats["median_non_suspect"],
        })
    io.write_summary("latency_summary.csv", out, list(out[0].keys()) if out else ["prompt_len"])


def memory_summary():
    rows = io.read_csv("memory.csv")
    grouped = group(rows, lambda row: int(row["prompt_len"]))
    out = []
    for prompt_len, group_rows in sorted(grouped.items()):
        ok = [row for row in group_rows if row.get("status") == "ok"]
        values = lambda field: [numeric(row[field]) for row in ok if numeric(row.get(field)) is not None]
        kv_prefill = stats.summarize(values("kv_bytes_prefill"))
        kv_decode = stats.summarize(values("kv_bytes_decode"))
        peak_alloc = stats.summarize(values("peak_allocated_bytes"))
        peak_reserved = stats.summarize(values("peak_reserved_bytes"))
        residual = stats.summarize(values("residual_bytes_decode"))
        allocator_gap = stats.summarize(values("allocator_gap_bytes"))
        out.append({
            "prompt_len": prompt_len,
            "n_ok": len(ok),
            "n_oom": sum(row.get("status") == "oom" for row in group_rows),
            "kv_bytes_prefill_median": kv_prefill["median"],
            "kv_bytes_decode_median": kv_decode["median"],
            "theoretical_kv_per_token": values("theoretical_kv_per_token")[0] if values("theoretical_kv_per_token") else "",
            "peak_allocated_median": peak_alloc["median"],
            "peak_reserved_median": peak_reserved["median"],
            "residual_decode_median": residual["median"],
            "allocator_gap_median": allocator_gap["median"],
        })
    io.write_summary("memory_summary.csv", out, list(out[0].keys()) if out else ["prompt_len"])


def batch_summary():
    rows = io.read_csv("batch.csv")
    grouped = group(rows, lambda row: (int(row["prompt_len"]), int(row["batch_size"])))
    out = []
    for (prompt_len, batch_size), group_rows in sorted(grouped.items()):
        ok = [row for row in group_rows if row.get("status") == "ok"]
        throughput = stats.summarize([
            numeric(row["throughput_tok_s"]) for row in ok if numeric(row["throughput_tok_s"]) is not None
        ])
        peak = stats.summarize([
            numeric(row["peak_allocated_bytes"]) for row in ok if numeric(row["peak_allocated_bytes"]) is not None
        ])
        out.append({
            "prompt_len": prompt_len,
            "batch_size": batch_size,
            "n_ok": len(ok),
            "n_oom": sum(row.get("status") == "oom" for row in group_rows),
            "throughput_median": throughput["median"],
            "throughput_non_suspect_median": throughput["median_non_suspect"],
            "throughput_n_flagged": throughput["n_flagged"],
            "peak_allocated_median": peak["median"],
        })
    io.write_summary("batch_summary.csv", out, list(out[0].keys()) if out else ["prompt_len"])

    boundary = []
    for prompt_len in sorted({int(row["prompt_len"]) for row in rows}):
        statuses = group(
            [row for row in rows if int(row["prompt_len"]) == prompt_len],
            lambda row: int(row["batch_size"]),
        )
        ok_sizes = [size for size, group_rows in statuses.items() if any(row.get("status") == "ok" for row in group_rows)]
        oom_sizes = [size for size, group_rows in statuses.items() if any(row.get("status") == "oom" for row in group_rows)]
        largest_ok = max(ok_sizes) if ok_sizes else None
        smallest_oom = min(oom_sizes) if oom_sizes else None
        width = smallest_oom - largest_ok if largest_ok is not None and smallest_oom is not None else None
        boundary.append({
            "prompt_len": prompt_len,
            "largest_ok": largest_ok,
            "smallest_oom": smallest_oom,
            "width": width,
            "within_factor_4": width <= 4 if width is not None else "na",
        })
    io.write_summary("batch_boundary.csv", boundary, list(boundary[0].keys()) if boundary else ["prompt_len"])


def crosscheck_summary():
    rows = io.read_csv("crosscheck.csv")
    grouped = group(rows, lambda row: int(row["prompt_len"]))
    out = []
    for prompt_len, group_rows in sorted(grouped.items()):
        ok = [row for row in group_rows if row.get("status") == "ok"]
        gaps = stats.summarize([
            numeric(row["gap_pct"]) for row in ok if numeric(row["gap_pct"]) is not None
        ])
        gen_itl = stats.summarize([
            numeric(row["generate_itl_ms"]) for row in ok if numeric(row["generate_itl_ms"]) is not None
        ])
        manual_itl = stats.summarize([
            numeric(row["manual_itl_ms"]) for row in ok if numeric(row["manual_itl_ms"]) is not None
        ])
        out.append({
            "prompt_len": prompt_len,
            "n_ok": len(ok),
            "generate_itl_median": gen_itl["median"],
            "manual_itl_median": manual_itl["median"],
            "gap_median_pct": gaps["median"],
            "gap_max_pct": gaps["max"],
            "within_3pct": gaps["max"] <= 3.0 if gaps["n"] else "na",
        })
    io.write_summary("crosscheck_summary.csv", out, list(out[0].keys()) if out else ["prompt_len"])


def input_robustness_summary():
    rows = io.read_csv("input_robustness.csv")
    diffs = stats.summarize([
        numeric(row["diff_pct"]) for row in rows
        if row.get("status") == "ok" and numeric(row["diff_pct"]) is not None
    ])
    out = [{
        "n_ok": diffs["n"],
        "diff_median_pct": diffs["median"],
        "diff_max_pct": diffs["max"],
        "within_2pct": diffs["max"] <= 2.0 if diffs["n"] else "na",
    }]
    io.write_summary("input_robustness_summary.csv", out, list(out[0].keys()))


def latency_model_eval_summary():
    rows = io.read_csv("latency_model_eval.csv")
    valid = [row for row in rows if row.get("status") == "ok"]
    out = []
    for field in ("ttft_linear_ape", "ttft_quad_ape", "itl_ape"):
        values = [numeric(row[field]) for row in valid if numeric(row[field]) is not None]
        if values:
            out.append({
                "metric": field,
                "n": len(values),
                "mape_pct": sum(values) / len(values),
                "max_ape_pct": max(values),
            })
    io.write_summary("latency_model_eval_summary.csv", out, list(out[0].keys()) if out else ["metric"])


def ceilings_summary():
    latency_rows = io.read_csv("latency.csv")
    memory_rows = io.read_csv("memory.csv")
    memory_by_length = {
        int(row["prompt_len"]): row for row in memory_rows if row.get("status") == "ok"
    }
    grouped = group(
        [row for row in latency_rows if row.get("status") == "ok"],
        lambda row: int(row["prompt_len"]),
    )
    out = []
    for prompt_len, group_rows in sorted(grouped.items()):
        if prompt_len not in memory_by_length:
            continue
        memory_row = memory_by_length[prompt_len]
        weights = numeric(memory_row["model_bytes"])
        params = numeric(memory_row["config_params"])
        kv_per_token = numeric(memory_row["theoretical_kv_per_token"])
        ttft = statistics.median([
            numeric(row["ttft_ms"]) for row in group_rows if numeric(row["ttft_ms"]) is not None
        ])
        itl = statistics.median([
            numeric(row["itl_ms_per_token"]) for row in group_rows if numeric(row["itl_ms_per_token"]) is not None
        ])
        roofline_ttft, compute_ms, bandwidth_ms = ceilings.roofline_ms(
            ceilings.prefill_flops_from_params(params, prompt_len),
            weights + kv_per_token * prompt_len,
        )
        decode_bytes = weights + kv_per_token * (prompt_len + 64)
        roofline_itl, _, decode_bandwidth_ms = ceilings.roofline_ms(2 * params, decode_bytes)
        out.append({
            "prompt_len": prompt_len,
            "measured_ttft_ms": ttft,
            "roofline_ttft_ms": roofline_ttft,
            "ttft_compute_bound_ms": compute_ms,
            "ttft_bandwidth_bound_ms": bandwidth_ms,
            "ttft_fraction_of_roofline": ttft / roofline_ttft if roofline_ttft else "nan",
            "measured_itl_ms": itl,
            "roofline_itl_ms": roofline_itl,
            "itl_bandwidth_bound_ms": decode_bandwidth_ms,
            "itl_fraction_of_roofline": itl / roofline_itl if roofline_itl else "nan",
        })
    io.write_summary("ceilings_summary.csv", out, list(out[0].keys()) if out else ["prompt_len"])


def main():
    config.ensure_dirs()
    latency_summary()
    memory_summary()
    batch_summary()
    crosscheck_summary()
    input_robustness_summary()
    latency_model_eval_summary()
    ceilings_summary()
    print("summaries written")


if __name__ == "__main__":
    main()
