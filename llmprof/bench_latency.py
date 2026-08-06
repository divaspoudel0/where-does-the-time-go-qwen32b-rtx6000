import argparse
import csv

import torch

from . import config, device, io, measure, model, provenance, timing, workloads

NAME = "latency.csv"
SPECIFIC = [
    "prompt_len", "repeat", "new_tokens", "ttft_ms", "itl_ms_per_token", "total_ms", "status",
]
SNAPSHOT = device.SNAPSHOT_KEYS


def columns():
    return list(provenance.base_row().keys()) + SPECIFIC + SNAPSHOT


def done_keys():
    rows = io.read_csv(NAME)
    return {(int(row["prompt_len"]), int(row["repeat"])) for row in rows if row.get("prompt_len")}


def prepare_inputs(tokenizer, prompt_len, seed, device_obj):
    special = set(tokenizer.all_special_ids) if hasattr(tokenizer, "all_special_ids") else set()
    ids = workloads.make_input_ids(tokenizer.vocab_size, prompt_len, seed=seed, special_token_ids=special)
    return ids.unsqueeze(0).to(device_obj)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-lens", default="128,256,512,1024,2048,4096")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--new-tokens", type=int, default=129)
    args = parser.parse_args()

    config.ensure_dirs()
    prompt_lens = [int(item) for item in args.prompt_lens.split(",")]
    model_obj, tokenizer, device_obj, actual_attn = model.load_model()
    base = provenance.base_row()
    base["attn_impl"] = actual_attn
    path = config.RAW / NAME
    done = done_keys()

    for prompt_len in prompt_lens:
        def warm_call(index):
            input_ids = prepare_inputs(tokenizer, prompt_len, config.SEED + index, device_obj)
            return measure.generate_once(model_obj, input_ids, args.new_tokens, tokenizer.eos_token_id)
        for index in range(args.warmup):
            try:
                warm_call(index)
            except torch.cuda.OutOfMemoryError:
                break
            device.clean()

    for repeat in range(args.repeats):
        for prompt_len in prompt_lens:
            if (prompt_len, repeat) in done:
                continue
            row = dict(base)
            row.update({
                "prompt_len": prompt_len,
                "repeat": repeat,
                "new_tokens": args.new_tokens,
                "ttft_ms": "",
                "itl_ms_per_token": "",
                "total_ms": "",
                "status": "ok",
            })
            try:
                input_ids = prepare_inputs(
                    tokenizer, prompt_len, config.SEED + repeat * 100003 + prompt_len, device_obj
                )
                ttft_ms, itl_ms, total_ms = measure.ttft_itl(
                    model_obj, input_ids, args.new_tokens, tokenizer.eos_token_id
                )
                row.update({
                    "ttft_ms": ttft_ms,
                    "itl_ms_per_token": itl_ms,
                    "total_ms": total_ms,
                })
            except torch.cuda.OutOfMemoryError:
                row["status"] = "oom"
                device.clean()
            except Exception as error:
                row["status"] = f"error:{type(error).__name__}:{error}"
                device.clean()
            row.update(device.gpu_snapshot())
            io.append_row(path, row, columns())
            done.add((prompt_len, repeat))
            print(f"latency plen={prompt_len} rep={repeat} {row['status']}", flush=True)
            device.clean()


if __name__ == "__main__":
    main()
