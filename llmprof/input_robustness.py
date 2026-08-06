import argparse

import torch

from . import config, device, io, measure, model, provenance, timing, workloads

NAME = "input_robustness.csv"
SPECIFIC = ["prompt_len", "repeat", "synthetic_ttft_ms", "real_ttft_ms", "diff_pct", "status"]
SNAPSHOT = device.SNAPSHOT_KEYS


def columns():
    return list(provenance.base_row().keys()) + SPECIFIC + SNAPSHOT


def done_keys():
    rows = io.read_csv(NAME)
    return {(int(row["prompt_len"]), int(row["repeat"])) for row in rows if row.get("prompt_len")}


def make_inputs(tokenizer, prompt_len, seed, mode, device_obj):
    special = set(tokenizer.all_special_ids) if hasattr(tokenizer, "all_special_ids") else set()
    if mode == "synthetic":
        ids = workloads.make_input_ids(
            tokenizer.vocab_size, prompt_len, seed=seed, special_token_ids=special
        )
    else:
        ids = workloads.make_real_text_ids(
            tokenizer, prompt_len, seed=seed, special_token_ids=special
        )
    return ids.unsqueeze(0).to(device_obj)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    config.ensure_dirs()
    model_obj, tokenizer, device_obj, actual_attn = model.load_model()
    base = provenance.base_row()
    base["attn_impl"] = actual_attn
    path = config.RAW / NAME
    done = done_keys()

    for mode in ("synthetic", "real"):
        for index in range(args.warmup):
            try:
                input_ids = make_inputs(
                    tokenizer, args.prompt_len, config.SEED + index, mode, device_obj
                )
                measure.measure_generate(model_obj, input_ids, 1, tokenizer.eos_token_id)
            except torch.cuda.OutOfMemoryError:
                break
            device.clean()

    for repeat in range(args.repeats):
        if (args.prompt_len, repeat) in done:
            continue
        row = dict(base)
        row.update({
            "prompt_len": args.prompt_len,
            "repeat": repeat,
            "synthetic_ttft_ms": "",
            "real_ttft_ms": "",
            "diff_pct": "",
            "status": "ok",
        })
        try:
            synthetic_ids = make_inputs(
                tokenizer, args.prompt_len, config.SEED + repeat * 100003, "synthetic", device_obj
            )
            real_ids = make_inputs(
                tokenizer, args.prompt_len, config.SEED + repeat * 100003, "real", device_obj
            )
            synthetic_ms, _ = timing.time_call(
                lambda: measure.generate_once(model_obj, synthetic_ids, 1, tokenizer.eos_token_id)
            )
            real_ms, _ = timing.time_call(
                lambda: measure.generate_once(model_obj, real_ids, 1, tokenizer.eos_token_id)
            )
            row.update({
                "synthetic_ttft_ms": synthetic_ms,
                "real_ttft_ms": real_ms,
                "diff_pct": abs(real_ms - synthetic_ms) / synthetic_ms * 100.0,
            })
        except torch.cuda.OutOfMemoryError:
            row["status"] = "oom"
            device.clean()
        except Exception as error:
            row["status"] = f"error:{type(error).__name__}:{error}"
            device.clean()
        row.update(device.gpu_snapshot())
        io.append_row(path, row, columns())
        done.add((args.prompt_len, repeat))
        print(f"input robustness rep={repeat} {row['status']}", flush=True)
        device.clean()


if __name__ == "__main__":
    main()
