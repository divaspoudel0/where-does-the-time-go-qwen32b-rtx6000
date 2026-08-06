"""Run manual-loop cross-check on a few prompt lengths."""

import csv
import gc
import os
from pathlib import Path

import torch

from src import crosscheck, gpu, load_model, workloads


def main():
    dry = os.environ.get("DRYRUN", "0") == "1"
    name = "DRYRUN_crosscheck.csv" if dry else "crosscheck.csv"
    path = Path("results/raw") / name
    lens = [int(x) for x in os.environ.get("CROSS_LENS", "256,1024,2048").split(",")]
    n_new = 129
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model.load_model()
    if not hasattr(model, "hf_device_map"):
        model.to(device)
    # read generate T1/TN medians from prefill.csv? We'll just recompute generate times
    cols = ["prompt_len", "generate_T1_ms", "generate_TN_ms", "manual_prefill_ms",
            "manual_decode_ms_per_tok", "generate_decode_ms_per_tok", "gap_pct", "status"]
    if not path.exists():
        with path.open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=cols).writeheader()
    for plen in lens:
        snap = gpu.gpu_snapshot()
        try:
            # generate T1
            import time
            special = set(tokenizer.all_special_ids) if hasattr(tokenizer, "all_special_ids") else set()
            vocab = tokenizer.vocab_size
            ids = workloads.make_input_ids(vocab, plen, seed=42, special_token_ids=special).unsqueeze(0).to(device)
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
            gen_decode = (tN - t1) / (n_new - 1)
            mprefill, mdecode = crosscheck.manual_loop(model, tokenizer, plen, n_new, device)
            gap = abs(mdecode - gen_decode) / gen_decode * 100 if gen_decode else float("nan")
            row = {"prompt_len": plen, "generate_T1_ms": t1, "generate_TN_ms": tN,
                   "manual_prefill_ms": mprefill, "manual_decode_ms_per_tok": mdecode,
                   "generate_decode_ms_per_tok": gen_decode, "gap_pct": gap, "status": "ok"}
            row.update(snap)
            with path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols + list(snap.keys()))
                # ensure header includes snap keys? keep simple: write only cols
            # rewrite simpler: append with cols only
            with path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writerow({k: row[k] for k in cols})
            print(f"crosscheck plen={plen} gap={gap:.2f}%", flush=True)
        except torch.cuda.OutOfMemoryError:
            with path.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=cols).writerow({"prompt_len": plen, "status": "oom"})
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            with path.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=cols).writerow({"prompt_len": plen, "status": f"error:{e}"})
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
