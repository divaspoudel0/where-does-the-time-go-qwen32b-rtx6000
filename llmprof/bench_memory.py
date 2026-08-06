import argparse

import torch

from . import cache, ceilings, config, device, io, model, provenance, timing, workloads

NAME = "memory.csv"
SPECIFIC = [
    "prompt_len", "repeat", "decode_steps", "prefill_ms", "decode_total_ms", "decode_step_ms",
    "m0_bytes", "model_bytes", "config_params", "kv_bytes_prefill", "kv_bytes_decode", "theoretical_kv_per_token",
    "peak_allocated_bytes", "peak_reserved_bytes", "residual_bytes_prefill",
    "residual_bytes_decode", "allocator_gap_bytes", "status",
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


def prefill_call(model_obj, input_ids):
    with torch.inference_mode():
        return model_obj(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=True)


def decode_call(model_obj, past, current, steps):
    with torch.inference_mode():
        for _ in range(steps):
            step = model_obj(input_ids=current, past_key_values=past, use_cache=True)
            past = step.past_key_values
            current = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return past


def warm_shape(model_obj, input_ids, steps):
    prefill_output = prefill_call(model_obj, input_ids)
    past = prefill_output.past_key_values
    current = prefill_output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    decode_call(model_obj, past, current, steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-lens", default="128,512,1024,2048,4096")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--decode-steps", type=int, default=8)
    args = parser.parse_args()

    config.ensure_dirs()
    prompt_lens = [int(item) for item in args.prompt_lens.split(",")]
    model_obj, tokenizer, device_obj, actual_attn = model.load_model()
    base = provenance.base_row()
    base["attn_impl"] = actual_attn
    m0_bytes = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    weights_bytes = ceilings.model_bytes(model_obj)
    config_param_count = ceilings.config_params(model_obj.config)
    kv_per_token = ceilings.kv_bytes_per_token(model_obj.config)
    path = config.RAW / NAME
    done = done_keys()

    for prompt_len in prompt_lens:
        for index in range(args.warmup):
            try:
                warm_shape(
                    model_obj,
                    prepare_inputs(tokenizer, prompt_len, config.SEED + index, device_obj),
                    args.decode_steps,
                )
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
                "decode_steps": args.decode_steps,
                "m0_bytes": m0_bytes,
                "model_bytes": weights_bytes,
                "config_params": config_param_count,
                "theoretical_kv_per_token": kv_per_token,
                "peak_allocated_bytes": "",
                "peak_reserved_bytes": "",
                "status": "ok",
            })
            try:
                input_ids = prepare_inputs(
                    tokenizer, prompt_len, config.SEED + repeat * 100003 + prompt_len, device_obj
                )
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                prefill_ms, prefill_output = timing.time_call(lambda: prefill_call(model_obj, input_ids))
                past = prefill_output.past_key_values
                current = prefill_output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                kv_prefill = cache.cache_tensor_bytes(past)
                decode_total_ms, final_cache = timing.time_call(
                    lambda: decode_call(model_obj, past, current, args.decode_steps)
                )
                kv_decode = cache.cache_tensor_bytes(final_cache)
                peak_alloc = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
                peak_reserved = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
                row.update({
                    "prefill_ms": prefill_ms,
                    "decode_total_ms": decode_total_ms,
                    "decode_step_ms": decode_total_ms / args.decode_steps,
                    "kv_bytes_prefill": kv_prefill,
                    "kv_bytes_decode": kv_decode,
                    "peak_allocated_bytes": peak_alloc,
                    "peak_reserved_bytes": peak_reserved,
                    "residual_bytes_prefill": max(0, peak_alloc - m0_bytes - kv_prefill),
                    "residual_bytes_decode": max(0, peak_alloc - m0_bytes - kv_decode),
                    "allocator_gap_bytes": max(0, peak_reserved - peak_alloc),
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
            print(f"memory plen={prompt_len} rep={repeat} {row['status']}", flush=True)
            device.clean()


if __name__ == "__main__":
    main()
