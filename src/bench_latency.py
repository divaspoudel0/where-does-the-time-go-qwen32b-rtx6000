"""Phases 2-3: prefill and decode latency vs prompt length."""

import csv
import gc
import os
import time
from pathlib import Path

import torch

from src import gpu, load_model, timing, workloads


def csv_path():
    dry = os.environ.get("DRYRUN", "0") == "1"
    name = "DRYRUN_prefill.csv" if dry else "prefill.csv"
    return Path("results/raw") / name


COLUMNS = ["run_id", "prompt_len", "repeat", "max_new_tokens", "T_ms", "status",
           "sm_clock_mhz", "mem_clock_mhz", "temp_c", "used_mem_bytes"]


def load_done(path):
    done = set()
    if not path.exists():
        return done
    with path.open(newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            done.add((int(row["prompt_len"]), int(row["repeat"]), int(row["max_new_tokens"])))
    return done


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if write_header:
            w.writeheader()
        w.writerow(row)
        f.flush()


def run_one(model, tokenizer, prompt_len, max_new_tokens, device):
    special = set(tokenizer.all_special_ids) if hasattr(tokenizer, "all_special_ids") else set()
    vocab = tokenizer.vocab_size
    ids = workloads.make_input_ids(vocab, prompt_len, seed=42, special_token_ids=special)
    input_ids = ids.unsqueeze(0).to(device)
    assert input_ids.shape[1] == prompt_len
    # verify token count roundtrip not needed; just shape
    gen_kwargs = dict(input_ids=input_ids, do_sample=False, use_cache=True,
                      min_new_tokens=max_new_tokens, max_new_tokens=max_new_tokens,
                      pad_token_id=tokenizer.eos_token_id)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t0 = None
    # timing via CUDA events
    if torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.inference_mode():
            out = model.generate(**gen_kwargs)
        end.record()
        torch.cuda.synchronize()
        elapsed = start.elapsed_time(end)
    else:
        import time
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**gen_kwargs)
        elapsed = (time.perf_counter() - t0) * 1000.0
    # verify output length
    new_tokens = out.shape[1] - input_ids.shape[1]
    if new_tokens != max_new_tokens:
        raise RuntimeError(f"expected {max_new_tokens} new tokens got {new_tokens}")
    return elapsed


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-lens", default="128,256,512,1024,2048,4096,8192")
    ap.add_argument("--repeats", type=int, default=int(os.environ.get("REPEATS", "10")))
    ap.add_argument("--warmup", type=int, default=int(os.environ.get("WARMUP", "3")))
    ap.add_argument("--decode-new-tokens", type=int, default=129)
    ap.add_argument("--max-prompt", type=int, default=None)
    args = ap.parse_args()

    run_id = os.environ.get("ORX_RUN_ID", "local")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model.load_model()
    model.to(device) if not hasattr(model, "hf_device_map") else None
    path = csv_path()
    done = load_done(path)
    lens = [int(x) for x in args.prompt_lens.split(",")]
    if args.max_prompt:
        lens = [p for p in lens if p <= args.max_prompt]

    for plen in lens:
        # prefill: T1 (max_new_tokens=1)
        for w in range(args.warmup):
            try:
                run_one(model, tokenizer, plen, 1, device)
            except torch.cuda.OutOfMemoryError:
                break
            except Exception as e:
                print("warmup err", e)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        for rep in range(args.repeats):
            if (plen, rep, 1) in done:
                continue
            snap = gpu.gpu_snapshot()
            try:
                elapsed = run_one(model, tokenizer, plen, 1, device)
                status = "ok"
            except torch.cuda.OutOfMemoryError:
                elapsed = float("nan")
                status = "oom"
                gc.collect()
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            except Exception as e:
                elapsed = float("nan")
                status = f"error:{e}"
            row = {"run_id": run_id, "prompt_len": plen, "repeat": rep,
                   "max_new_tokens": 1, "T_ms": elapsed, "status": status}
            row.update(snap)
            append_row(path, row)
            done.add((plen, rep, 1))
            print(f"prefill plen={plen} rep={rep} {elapsed} {status}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # decode: TN (max_new_tokens=decode_new_tokens)
        for w in range(args.warmup):
            try:
                run_one(model, tokenizer, plen, args.decode_new_tokens, device)
            except torch.cuda.OutOfMemoryError:
                break
            except Exception as e:
                print("warmup err", e)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        for rep in range(args.repeats):
            if (plen, rep, args.decode_new_tokens) in done:
                continue
            snap = gpu.gpu_snapshot()
            try:
                elapsed = run_one(model, tokenizer, plen, args.decode_new_tokens, device)
                status = "ok"
            except torch.cuda.OutOfMemoryError:
                elapsed = float("nan")
                status = "oom"
                gc.collect()
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            except Exception as e:
                elapsed = float("nan")
                status = f"error:{e}"
            row = {"run_id": run_id, "prompt_len": plen, "repeat": rep,
                   "max_new_tokens": args.decode_new_tokens, "T_ms": elapsed, "status": status}
            row.update(snap)
            append_row(path, row)
            done.add((plen, rep, args.decode_new_tokens))
            print(f"decode plen={plen} rep={rep} {elapsed} {status}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # manual loop cross-check on 3 prompt lengths
    cross_path = Path("results/raw") / ("DRYRUN_crosscheck.csv" if os.environ.get("DRYRUN") == "1" else "crosscheck.csv")
    cross_cols = ["prompt_len", "method", "ms_per_token", "status"]
    # simple: record T1 and TN already; compute gap not here. We'll add a separate small check.
    print("DONE bench_latency")


if __name__ == "__main__":
    main()
