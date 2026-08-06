"""Phase 6: latency model, held-out evaluation, profiler, simulation."""

import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from src import load_model, timing, workloads


def dry():
    return os.environ.get("DRYRUN", "0") == "1"


def prefill_csv():
    return Path("results/raw") / ("DRYRUN_prefill.csv" if dry() else "prefill.csv")


def load_training():
    rows = list(csv.DictReader(prefill_csv().open()))
    t1_by = {}
    tn_by = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        plen = int(r["prompt_len"])
        mn = int(r["max_new_tokens"])
        t = float(r["T_ms"])
        if mn == 1:
            t1_by.setdefault(plen, []).append(t)
        else:
            tn_by.setdefault(plen, []).append((mn, t))
    prefill_med = {p: float(np.median(v)) for p, v in t1_by.items()}
    decode_med = {}
    for p in prefill_med:
        ts = [t for (mn, t) in tn_by.get(p, []) if mn == 129]
        if ts and p in prefill_med:
            tn = float(np.median(ts))
            t1 = prefill_med[p]
            decode_med[p] = (tn - t1) / 128.0
    return prefill_med, decode_med


def fit():
    prefill_med, decode_med = load_training()
    held_out_prompts = [1024, 3072]
    train_prompts = [p for p in prefill_med if p not in held_out_prompts]
    xs = np.array(train_prompts, dtype=float)
    ys = np.array([prefill_med[p] for p in train_prompts], dtype=float)
    coef_p_lin = np.polyfit(xs, ys, 1)
    coef_p_quad = np.polyfit(xs, ys, 2)
    xs_d = np.array([p + 64 for p in train_prompts], dtype=float)
    ys_d = np.array([decode_med[p] for p in train_prompts], dtype=float)
    coef_d = np.polyfit(xs_d, ys_d, 1)
    flops_peak = [2 * 32e9 * p / (prefill_med[p] / 1000.0) for p in train_prompts]
    return coef_p_lin, coef_p_quad, coef_d, held_out_prompts, prefill_med, decode_med, flops_peak


def measure_config(model, tokenizer, device, plen, n_new):
    special = set(tokenizer.all_special_ids) if hasattr(tokenizer, "all_special_ids") else set()
    vocab = tokenizer.vocab_size
    ids = workloads.make_input_ids(vocab, plen, seed=42, special_token_ids=special).unsqueeze(0).to(device)
    import time
    gk1 = dict(input_ids=ids, do_sample=False, use_cache=True, min_new_tokens=1, max_new_tokens=1, pad_token_id=tokenizer.eos_token_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.inference_mode():
        model.generate(**gk1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = (time.perf_counter() - t) * 1000.0
    gkN = dict(input_ids=ids, do_sample=False, use_cache=True, min_new_tokens=n_new, max_new_tokens=n_new, pad_token_id=tokenizer.eos_token_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.inference_mode():
        model.generate(**gkN)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    tN = (time.perf_counter() - t) * 1000.0
    decode_ms = (tN - t1) / max(1, n_new - 1)
    return t1, decode_ms


def main():
    os.makedirs("results/summary", exist_ok=True)
    coef_p_lin, coef_p_quad, coef_d, held_prompts, prefill_med, decode_med, flops_peak = fit()
    print("prefill linear coef (slope, intercept):", coef_p_lin.tolist(), flush=True)
    print("prefill quad coef:", coef_p_quad.tolist(), flush=True)
    print("decode coef (slope, intercept):", coef_d.tolist(), flush=True)
    print("estimated peak FLOPs (median):", float(np.median(flops_peak)), flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model.load_model()
    if not hasattr(model, "hf_device_map"):
        model.to(device)

    out_rows = []
    for plen in held_prompts:
        try:
            t1, dec = measure_config(model, tokenizer, device, plen, 129)
            pred_lin = float(np.polyval(coef_p_lin, plen))
            pred_quad = float(np.polyval(coef_p_quad, plen))
            pred_decode = float(np.polyval(coef_d, plen + 64))
            out_rows.append({"type": "heldout_prompt", "prompt_len": plen, "new_tokens": 129,
                            "actual_prefill_ms": t1,
                            "pred_prefill_linear_ms": pred_lin,
                            "prefill_linear_err_pct": abs(pred_lin - t1) / t1 * 100,
                            "pred_prefill_quad_ms": pred_quad,
                            "prefill_quad_err_pct": abs(pred_quad - t1) / t1 * 100,
                            "actual_decode_ms": dec, "pred_decode_ms": pred_decode,
                            "decode_err_pct": abs(pred_decode - dec) / dec * 100})
            print(f"heldout prompt {plen}: prefill lin err {abs(pred_lin-t1)/t1*100:.1f}% quad err {abs(pred_quad-t1)/t1*100:.1f}% decode err {abs(pred_decode-dec)/dec*100:.1f}%", flush=True)
        except torch.cuda.OutOfMemoryError:
            out_rows.append({"type": "heldout_prompt", "prompt_len": plen, "new_tokens": 129, "status": "oom"})
            gc_clean()

    for n_new in [64, 256]:
        plen = 512
        try:
            t1, dec = measure_config(model, tokenizer, device, plen, n_new + 1)
            pred_lin = float(np.polyval(coef_p_lin, plen))
            pred_quad = float(np.polyval(coef_p_quad, plen))
            ctx = plen + n_new // 2
            pred_decode = float(np.polyval(coef_d, ctx))
            out_rows.append({"type": "heldout_outputlen", "prompt_len": plen, "new_tokens": n_new,
                            "actual_prefill_ms": t1,
                            "pred_prefill_linear_ms": pred_lin,
                            "prefill_linear_err_pct": abs(pred_lin - t1) / t1 * 100,
                            "pred_prefill_quad_ms": pred_quad,
                            "prefill_quad_err_pct": abs(pred_quad - t1) / t1 * 100,
                            "actual_decode_ms": dec, "pred_decode_ms": pred_decode,
                            "decode_err_pct": abs(pred_decode - dec) / dec * 100})
            print(f"heldout outputlen {n_new}: decode err {abs(pred_decode-dec)/dec*100:.1f}%", flush=True)
        except torch.cuda.OutOfMemoryError:
            out_rows.append({"type": "heldout_outputlen", "prompt_len": plen, "new_tokens": n_new, "status": "oom"})
            gc_clean()

    suffix = "DRYRUN_" if dry() else ""
    path = Path("results/summary") / f"{suffix}latency_model_eval.csv"
    if out_rows:
        cols = list(out_rows[0].keys())
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in out_rows:
                w.writerow(r)
    (Path("results/summary") / f"{suffix}latency_model_coefs.json").write_text(
        json.dumps({"prefill_linear": coef_p_lin.tolist(), "prefill_quadratic": coef_p_quad.tolist(),
                    "decode": coef_d.tolist(), "held_out_prompts": held_prompts,
                    "estimated_peak_flops": float(np.median(flops_peak))}, indent=2))

    try:
        run_profiler(model, tokenizer, device)
    except Exception as e:
        print("profiler skipped:", e, flush=True)

    try:
        simulate(coef_p_lin, coef_d)
    except Exception as e:
        print("sim skipped:", e, flush=True)


def gc_clean():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_profiler(model, tokenizer, device):
    from torch.profiler import ProfilerActivity, profile
    special = set(tokenizer.all_special_ids) if hasattr(tokenizer, "all_special_ids") else set()
    vocab = tokenizer.vocab_size
    ids = workloads.make_input_ids(vocab, 1024, seed=42, special_token_ids=special).unsqueeze(0).to(device)
    suffix = "DRYRUN_" if dry() else ""
    with profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else []),
                 record_shapes=True) as prof:
        with torch.inference_mode():
            model.generate(input_ids=ids, do_sample=False, use_cache=True,
                           min_new_tokens=4, max_new_tokens=4,
                           pad_token_id=tokenizer.eos_token_id)
    key = "self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total"
    table = prof.key_averages().table(sort_by=key, row_limit=15)
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    (Path("results/summary") / f"{suffix}profiler_top.txt").write_text(table)
    print("profiler captured", flush=True)


def simulate(coef_p, coef_d):
    reqs = [128, 256, 512, 1024, 512, 256]
    budget_ms = 5000.0
    def pred_time(plen, n_new):
        pf = float(np.polyval(coef_p, plen))
        dec = float(np.polyval(coef_d, plen + n_new // 2)) * (n_new - 1)
        return pf + dec
    naive_total = sum(pred_time(p, 128) for p in reqs)
    caps = [128 for _ in reqs]
    while sum(pred_time(p, c) for p, c in zip(reqs, caps)) > budget_ms and any(c > 1 for c in caps):
        i = max(range(len(caps)), key=lambda i: caps[i])
        caps[i] = max(1, caps[i] - 8)
    model_total = sum(pred_time(p, c) for p, c in zip(reqs, caps))
    sim = {"budget_ms": budget_ms, "naive_total_ms": naive_total,
           "naive_within_budget": naive_total <= budget_ms,
           "model_total_ms": model_total, "model_within_budget": model_total <= budget_ms,
           "caps": caps}
    suffix = "DRYRUN_" if dry() else ""
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    (Path("results/summary") / f"{suffix}sim.json").write_text(json.dumps(sim, indent=2))
    print("sim:", sim, flush=True)


if __name__ == "__main__":
    main()
