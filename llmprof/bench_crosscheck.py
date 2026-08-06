import argparse

import torch

from . import config, device, io, measure, model, provenance, workloads

NAME = "crosscheck.csv"
SPECIFIC = [
    "prompt_len", "repeat", "new_tokens", "generate_ttft_ms", "generate_itl_ms",
    "manual_prefill_ms", "manual_itl_ms", "gap_pct", "status",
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
    parser.add_argument("--prompt-lens", default="256,1024,2048")
    parser.add_argument("--repeats", type=int, default=5)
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
        for index in range(args.warmup):
            try:
                input_ids = prepare_inputs(tokenizer, prompt_len, config.SEED + index, device_obj)
                measure.ttft_itl(model_obj, input_ids, args.new_tokens, tokenizer.eos_token_id)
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
                "generate_ttft_ms": "",
                "generate_itl_ms": "",
                "manual_prefill_ms": "",
                "manual_itl_ms": "",
                "gap_pct": "",
                "status": "ok",
            })
            try:
                input_ids = prepare_inputs(
                    tokenizer, prompt_len, config.SEED + repeat * 100003 + prompt_len, device_obj
                )
                gen_ttft, gen_itl, _ = measure.ttft_itl(
                    model_obj, input_ids, args.new_tokens, tokenizer.eos_token_id
                )
                manual_prefill, manual_itl, cache = measure.manual_prefill_decode(
                    model_obj, input_ids, args.new_tokens
                )
                gap = abs(manual_itl - gen_itl) / gen_itl * 100.0
                row.update({
                    "generate_ttft_ms": gen_ttft,
                    "generate_itl_ms": gen_itl,
                    "manual_prefill_ms": manual_prefill,
                    "manual_itl_ms": manual_itl,
                    "gap_pct": gap,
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
            print(f"crosscheck plen={prompt_len} rep={repeat} {row['status']}", flush=True)
            device.clean()


if __name__ == "__main__":
    main()
