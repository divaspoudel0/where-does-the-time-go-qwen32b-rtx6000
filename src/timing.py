"""CUDA-event timing helpers and bootstrap confidence intervals."""

import random

import torch


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cuda_event_time(fn, *args, **kwargs):
    """Time a callable using CUDA events; returns (result, elapsed_ms)."""
    if torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn(*args, **kwargs)
        end.record()
        torch.cuda.synchronize()
        return out, start.elapsed_time(end)
    import time
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, (time.perf_counter() - t0) * 1000.0


def bootstrap_ci_median(values, n_resamples=10000, seed=0, alpha=0.05):
    """Return (median, (lo, hi)) 95% bootstrap CI of the median."""
    if not values:
        return float("nan"), (float("nan"), float("nan"))
    vals = list(values)
    n = len(vals)
    rng = random.Random(seed)
    medians = []
    for _ in range(n_resamples):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        s = sorted(sample)
        m = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0
        medians.append(m)
    medians.sort()
    lo_idx = int(n_resamples * (alpha / 2))
    hi_idx = int(n_resamples * (1 - alpha / 2)) - 1
    lo_idx = max(0, min(lo_idx, n_resamples - 1))
    hi_idx = max(0, min(hi_idx, n_resamples - 1))
    import statistics
    med = statistics.median(vals)
    return med, (medians[lo_idx], medians[hi_idx])


def summarize(values):
    """Return dict with median,min,max,iqr,ci_lo,ci_hi,n."""
    import statistics
    if not values:
        return {"n": 0, "median": float("nan"), "min": float("nan"),
                "max": float("nan"), "iqr": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan")}
    s = sorted(values)
    n = len(s)
    q1 = s[n // 4] if n >= 4 else s[0]
    q3 = s[(3 * n) // 4] if n >= 4 else s[-1]
    med, (lo, hi) = bootstrap_ci_median(values)
    return {"n": n, "median": med, "min": s[0], "max": s[-1],
            "iqr": q3 - q1, "ci_lo": lo, "ci_hi": hi}
