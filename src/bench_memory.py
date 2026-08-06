"""Phase 4: memory vs context length."""

import csv
import gc
import json
import os
from pathlib import Path

import torch

from src import gpu, load_model, workloads


def m0_path():
    dry = os.environ.get("DRYRUN", "0") == "1"
    name = "DRYRUN_M0.json" if dry else "M0.json"
    return Path("results/raw") / name


def csv_path():
    dry = os.environ.get("DRYRUN", "0") == "1"
    name = "DRYRUN_memory.csv" if dry else "memory.csv"
    return Path("results/raw") / name


def theoretical_kv_per_token(cfg):
    num_layers = cfg.num_hidden_layers
    num_kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    bytes_per = 2  # fp16
    return 2 * num_layers * num_kv_heads * head_dim * bytes_per


def record_m0(model):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    alloc = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    snap = gpu.gpu_snapshot()
    info = {"allocated_bytes": alloc, "reserved_bytes": reserved,
            "nvidia_used_bytes": snap.get("used_mem_bytes")}
    Path("results/raw").mkdir(parents=True, exist_ok=True)
    m0_path().write_text(json.dumps(info, indent=2))
    return info


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-lens", default="128,256,512,1024,2048,4096,8192")
    ap.add_argument("--repeats", type=int, default=1)  # memory is deterministic-ish; one trial per setting
    args = ap.parse_args()

    run_id = os.environ.get("ORX_RUN_ID", "local")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model.load_model()
    if not hasattr(model, "hf_device_map"):
        model.to(device)
    m0 = record_m0(model)
    m0_bytes = m0["allocated_bytes"]
    cfg = model.config
    kv_per_tok = theoretical_kv_per_token(cfg)
    print(f"M0 allocated={m0_bytes} kv_per_token_theory={kv_per_tok}", flush=True)

    path = csv_path()
    cols = ["run_id", "prompt_len", "phase", "peak_allocated_bytes", "peak_reserved_bytes",
            "m0_bytes", "kv_growth_bytes", "theoretical_kv_bytes", "nvidia_used_bytes", "status"]
    if not path.exists():
        with path.open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=cols).writeheader()

    lens = [int(x) for x in args.prompt_lens.split(",")]
    for plen in lens:
        special = set(tokenizer.all_special_ids) if hasattr(tokenizer, "all_special_ids") else set()
        vocab = tokenizer.vocab_size
        ids = workloads.make_input_ids(vocab, plen, seed=42, special_token_ids=special).unsqueeze(0).to(device)
        # prefill
        for phase, mn in [("prefill", 1), ("decode", 129)]:
            torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                gen_kwargs = dict(input_ids=ids, do_sample=False, use_cache=True,
                                  min_new_tokens=mn, max_new_tokens=mn,
                                  pad_token_id=tokenizer.eos_token_id)
                with torch.inference_mode():
                    model.generate(**gen_kwargs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                peak_alloc = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
                peak_res = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
                snap = gpu.gpu_snapshot()
                row = {"run_id": run_id, "prompt_len": plen, "phase": phase,
                       "peak_allocated_bytes": peak_alloc, "peak_reserved_bytes": peak_res,
                       "m0_bytes": m0_bytes, "kv_growth_bytes": peak_alloc - m0_bytes,
                       "theoretical_kv_bytes": kv_per_tok * plen, "nvidia_used_bytes": snap.get("used_mem_bytes"),
                       "status": "ok"}
                with path.open("a", newline="") as f:
                    csv.DictWriter(f, fieldnames=cols).writerow(row)
                print(f"mem plen={plen} phase={phase} growth={peak_alloc-m0_bytes}", flush=True)
            except torch.cuda.OutOfMemoryError:
                with path.open("a", newline="") as f:
                    csv.DictWriter(f, fieldnames=cols).writerow(
                        {"run_id": run_id, "prompt_len": plen, "phase": phase, "status": "oom"})
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as e:
                with path.open("a", newline="") as f:
                    csv.DictWriter(f, fieldnames=cols).writerow(
                        {"run_id": run_id, "prompt_len": plen, "phase": phase, "status": f"error:{e}"})
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
