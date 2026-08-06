"""Phase 5: batch scaling."""

import csv
import gc
import os
from pathlib import Path

import torch

from src import gpu, load_model, workloads


def csv_path():
    dry = os.environ.get("DRYRUN", "0") == "1"
    name = os.environ.get("BATCH_CSV_NAME")
    if not name:
        name = "DRYRUN_batch.csv" if dry else "batch.csv"
    return Path("results/raw") / name


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-lens", default="512,1024")
    ap.add_argument("--batch-sizes", default="1,2,4,8,16,32")
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=int(os.environ.get("REPEATS", "5")))
    ap.add_argument("--warmup", type=int, default=int(os.environ.get("WARMUP", "1")))
    args = ap.parse_args()

    run_id = os.environ.get("ORX_RUN_ID", "local")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model.load_model()
    if not hasattr(model, "hf_device_map"):
        model.to(device)
    special = set(tokenizer.all_special_ids) if hasattr(tokenizer, "all_special_ids") else set()
    vocab = tokenizer.vocab_size

    path = csv_path()
    cols = ["run_id", "prompt_len", "batch_size", "repeat", "new_tokens", "total_ms",
            "ms_per_generated_token", "throughput_tok_s", "peak_allocated_bytes",
            "peak_reserved_bytes", "status"]
    if not path.exists():
        with path.open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=cols).writeheader()

    for plen in [int(x) for x in args.prompt_lens.split(",")]:
        for bs in [int(x) for x in args.batch_sizes.split(",")]:
            batch = workloads.make_batch(vocab, plen, bs, seed=42, special_token_ids=special).to(device)
            # warmup
            for _ in range(args.warmup):
                try:
                    gk = dict(input_ids=batch, attention_mask=torch.ones_like(batch), do_sample=False, use_cache=True,
                              min_new_tokens=args.new_tokens, max_new_tokens=args.new_tokens,
                              pad_token_id=tokenizer.eos_token_id)
                    with torch.inference_mode():
                        model.generate(**gk)
                except torch.cuda.OutOfMemoryError:
                    break
                except Exception:
                    pass
                gc_collect()
            for rep in range(args.repeats):
                torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                try:
                    gk = dict(input_ids=batch, attention_mask=torch.ones_like(batch), do_sample=False, use_cache=True,
                              min_new_tokens=args.new_tokens, max_new_tokens=args.new_tokens,
                              pad_token_id=tokenizer.eos_token_id)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    import time
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        out = model.generate(**gk)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    peak_alloc = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
                    peak_res = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
                    total_tokens = bs * args.new_tokens
                    ms_per = elapsed / total_tokens
                    thr = total_tokens / (elapsed / 1000.0)
                    row = {"run_id": run_id, "prompt_len": plen, "batch_size": bs, "repeat": rep,
                           "new_tokens": args.new_tokens, "total_ms": elapsed,
                           "ms_per_generated_token": ms_per, "throughput_tok_s": thr,
                           "peak_allocated_bytes": peak_alloc, "peak_reserved_bytes": peak_res,
                           "status": "ok"}
                    with path.open("a", newline="") as f:
                        csv.DictWriter(f, fieldnames=cols).writerow(row)
                    print(f"batch plen={plen} bs={bs} rep={rep} thr={thr:.1f}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    with path.open("a", newline="") as f:
                        csv.DictWriter(f, fieldnames=cols).writerow(
                            {"run_id": run_id, "prompt_len": plen, "batch_size": bs, "repeat": rep,
                             "new_tokens": args.new_tokens, "status": "oom"})
                    print(f"batch plen={plen} bs={bs} OOM", flush=True)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    break
                except Exception as e:
                    with path.open("a", newline="") as f:
                        csv.DictWriter(f, fieldnames=cols).writerow(
                            {"run_id": run_id, "prompt_len": plen, "batch_size": bs, "repeat": rep,
                             "new_tokens": args.new_tokens, "status": f"error:{e}"})
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


def gc_collect():
    import gc as _gc
    _gc.collect()


if __name__ == "__main__":
    main()
