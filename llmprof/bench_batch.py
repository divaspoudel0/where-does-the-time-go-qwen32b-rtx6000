import argparse

import torch

from . import config, device, io, measure, model, provenance, timing, workloads

NAME = "batch.csv"
SPECIFIC = [
    "prompt_len", "batch_size", "repeat", "phase", "new_tokens", "total_ms",
    "throughput_tok_s", "peak_allocated_bytes", "peak_reserved_bytes", "status",
]
SNAPSHOT = device.SNAPSHOT_KEYS


def columns():
    return list(provenance.base_row().keys()) + SPECIFIC + SNAPSHOT


def read_rows():
    return io.read_csv(NAME)


def done_keys():
    return {
        (int(row["prompt_len"]), int(row["batch_size"]), int(row["repeat"]))
        for row in read_rows()
        if row.get("prompt_len")
    }


def statuses_for(prompt_len, batch_size):
    rows = [
        row for row in read_rows()
        if int(row["prompt_len"]) == prompt_len and int(row["batch_size"]) == batch_size
    ]
    return [row.get("status") for row in rows]


def prepare_batch(tokenizer, prompt_len, batch_size, seed, device_obj):
    special = set(tokenizer.all_special_ids) if hasattr(tokenizer, "all_special_ids") else set()
    ids = workloads.make_batch(
        tokenizer.vocab_size, prompt_len, batch_size, seed=seed, special_token_ids=special
    )
    return ids.to(device_obj)


def warm_setting(model_obj, tokenizer, device_obj, prompt_len, batch_size, new_tokens, warmup):
    input_ids = prepare_batch(
        tokenizer, prompt_len, batch_size, config.SEED + batch_size * 1009 + prompt_len, device_obj
    )
    for index in range(warmup):
        try:
            measure.generate_once(model_obj, input_ids, new_tokens, tokenizer.eos_token_id)
        except torch.cuda.OutOfMemoryError:
            break
        device.clean()
    return input_ids


def run_repeat(model_obj, tokenizer, device_obj, base, path, input_ids, prompt_len, batch_size, repeat, new_tokens, phase, done):
    if (prompt_len, batch_size, repeat) in done:
        return
    row = dict(base)
    row.update({
        "prompt_len": prompt_len,
        "batch_size": batch_size,
        "repeat": repeat,
        "phase": phase,
        "new_tokens": new_tokens,
        "total_ms": "",
        "throughput_tok_s": "",
        "peak_allocated_bytes": "",
        "peak_reserved_bytes": "",
        "status": "ok",
    })
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        total_ms, _ = timing.time_call(
            lambda: measure.generate_once(model_obj, input_ids, new_tokens, tokenizer.eos_token_id)
        )
        peak_alloc = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        peak_reserved = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
        row.update({
            "total_ms": total_ms,
            "throughput_tok_s": batch_size * new_tokens / (total_ms / 1000.0),
            "peak_allocated_bytes": peak_alloc,
            "peak_reserved_bytes": peak_reserved,
        })
    except torch.cuda.OutOfMemoryError:
        row["status"] = "oom"
        device.clean()
    except Exception as error:
        row["status"] = f"error:{type(error).__name__}:{error}"
        device.clean()
    row.update(device.gpu_snapshot())
    io.append_row(path, row, columns())
    done.add((prompt_len, batch_size, repeat))
    print(f"batch plen={prompt_len} bs={batch_size} rep={repeat} {row['status']}", flush=True)
    device.clean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-lens", default="512,1024")
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,32,64")
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    config.ensure_dirs()
    prompt_lens = [int(item) for item in args.prompt_lens.split(",")]
    batch_sizes = [int(item) for item in args.batch_sizes.split(",")]
    model_obj, tokenizer, device_obj, actual_attn = model.load_model()
    base = provenance.base_row()
    base["attn_impl"] = actual_attn
    path = config.RAW / NAME
    done = done_keys()
    inputs = {}
    for prompt_len in prompt_lens:
        for batch_size in batch_sizes:
            inputs[(prompt_len, batch_size)] = warm_setting(
                model_obj, tokenizer, device_obj, prompt_len, batch_size,
                args.new_tokens, args.warmup,
            )

    for repeat in range(args.repeats):
        for prompt_len in prompt_lens:
            for batch_size in batch_sizes:
                run_repeat(
                    model_obj, tokenizer, device_obj, base, path,
                    inputs[(prompt_len, batch_size)], prompt_len, batch_size, repeat,
                    args.new_tokens, "sweep", done,
                )

    for prompt_len in prompt_lens:
        tested = {
            int(row["batch_size"]) for row in read_rows() if int(row["prompt_len"]) == prompt_len
        }
        ok_sizes = [
            size for size in tested
            if any(status == "ok" for status in statuses_for(prompt_len, size))
            and "oom" not in statuses_for(prompt_len, size)
        ]
        oom_sizes = [
            size for size in tested if "oom" in statuses_for(prompt_len, size)
        ]
        if not ok_sizes or not oom_sizes:
            continue
        low = max(ok_sizes)
        high = min(oom_sizes)
        while high - low > 4:
            middle = (low + high) // 2
            if middle in tested:
                if middle in ok_sizes:
                    low = middle
                else:
                    high = middle
                continue
            boundary_inputs = warm_setting(
                model_obj, tokenizer, device_obj, prompt_len, middle,
                args.new_tokens, args.warmup,
            )
            for repeat in range(args.repeats):
                run_repeat(
                    model_obj, tokenizer, device_obj, base, path, boundary_inputs,
                    prompt_len, middle, repeat, args.new_tokens, "boundary", done,
                )
            tested.add(middle)
            statuses = statuses_for(prompt_len, middle)
            if "oom" in statuses:
                oom_sizes.append(middle)
                high = middle
            elif any(status == "ok" for status in statuses):
                ok_sizes.append(middle)
                low = middle
            else:
                break


if __name__ == "__main__":
    main()
