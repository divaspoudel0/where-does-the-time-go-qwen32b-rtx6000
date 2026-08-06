import argparse
import json
import statistics

import numpy as np
import torch

from . import ceilings, config, device, io, measure, model, provenance, stats, workloads

TRAIN_CSV = "latency.csv"
EVAL_CSV = "latency_model_eval.csv"
SPECIFIC = [
    "case_type", "prompt_len", "new_tokens", "repeat", "actual_ttft_ms", "actual_itl_ms",
    "pred_ttft_linear_ms", "pred_ttft_quad_ms", "pred_itl_ms", "roofline_ttft_ms",
    "roofline_itl_ms", "ttft_linear_ape", "ttft_quad_ape", "itl_ape", "status",
]
SNAPSHOT = device.SNAPSHOT_KEYS


def columns():
    return list(provenance.base_row().keys()) + SPECIFIC + SNAPSHOT


def numeric(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def training_medians():
    rows = [
        row for row in io.read_csv(TRAIN_CSV)
        if row.get("status") == "ok" and int(float(row.get("new_tokens", 0))) == 129
    ]
    groups = {}
    for row in rows:
        prompt_len = int(row["prompt_len"])
        groups.setdefault(prompt_len, {"ttft": [], "itl": []})
        ttft = numeric(row["ttft_ms"])
        itl = numeric(row["itl_ms_per_token"])
        if ttft is not None:
            groups[prompt_len]["ttft"].append(ttft)
        if itl is not None:
            groups[prompt_len]["itl"].append(itl)
    return {
        prompt_len: {
            "ttft": statistics.median(values["ttft"]),
            "itl": statistics.median(values["itl"]),
        }
        for prompt_len, values in groups.items()
        if values["ttft"] and values["itl"]
    }


def prepare_inputs(tokenizer, prompt_len, seed, device_obj):
    special = set(tokenizer.all_special_ids) if hasattr(tokenizer, "all_special_ids") else set()
    ids = workloads.make_input_ids(tokenizer.vocab_size, prompt_len, seed=seed, special_token_ids=special)
    return ids.unsqueeze(0).to(device_obj)


def ape(actual, predicted):
    if actual == 0:
        return float("nan")
    return abs(predicted - actual) / abs(actual) * 100.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-lens", default="128,256,512,1024,2048,4096")
    parser.add_argument("--holdout-prompts", default="768,3072")
    parser.add_argument("--holdout-outputs", default="32,96")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    config.ensure_dirs()
    medians = training_medians()
    train_lens = [int(item) for item in args.train_lens.split(",")]
    available = [length for length in train_lens if length in medians]
    if len(available) < 3:
        raise RuntimeError(f"not enough training lengths: {available}")
    xs = np.array(available, dtype=float)
    ttfts = np.array([medians[length]["ttft"] for length in available], dtype=float)
    itls = np.array([medians[length]["itl"] for length in available], dtype=float)
    coef_linear = np.polyfit(xs, ttfts, 1)
    coef_quad = np.polyfit(xs, ttfts, 2)
    contexts = np.array([length + 64 for length in available], dtype=float)
    coef_itl = np.polyfit(contexts, itls, 1)

    fit_payload = {
        "train_lengths": available,
        "train_ttft_by_length": {str(length): medians[length]["ttft"] for length in available},
        "train_itl_by_length": {str(length): medians[length]["itl"] for length in available},
        "ttft_linear_coef": coef_linear.tolist(),
        "ttft_quad_coef": coef_quad.tolist(),
        "itl_coef": coef_itl.tolist(),
    }
    (config.SUMMARY / "latency_model_fit.json").write_text(
        json.dumps(fit_payload, indent=2), encoding="utf-8"
    )

    model_obj, tokenizer, device_obj, actual_attn = model.load_model()
    base = provenance.base_row()
    base["attn_impl"] = actual_attn
    weights_bytes = ceilings.model_bytes(model_obj)
    kv_per_token = ceilings.kv_bytes_per_token(model_obj.config)
    params = ceilings.config_params(model_obj.config)
    path = config.RAW / EVAL_CSV
    done = {
        (row.get("case_type"), int(row["prompt_len"]), int(row["new_tokens"]), int(row["repeat"]))
        for row in io.read_csv(EVAL_CSV)
        if row.get("prompt_len")
    }

    cases = []
    for prompt_len in [int(item) for item in args.holdout_prompts.split(",")]:
        cases.append(("heldout_prompt", prompt_len, 129))
    for new_tokens in [int(item) for item in args.holdout_outputs.split(",")]:
        cases.append(("heldout_outputlen", 512, new_tokens))

    for case_type, prompt_len, new_tokens in cases:
        for index in range(args.warmup):
            try:
                input_ids = prepare_inputs(
                    tokenizer, prompt_len, config.SEED + index, device_obj
                )
                measure.ttft_itl(model_obj, input_ids, new_tokens, tokenizer.eos_token_id)
            except torch.cuda.OutOfMemoryError:
                break
            device.clean()

    for repeat in range(args.repeats):
        for case_type, prompt_len, new_tokens in cases:
            key = (case_type, prompt_len, new_tokens, repeat)
            if key in done:
                continue
            row = dict(base)
            row.update({
                "case_type": case_type,
                "prompt_len": prompt_len,
                "new_tokens": new_tokens,
                "repeat": repeat,
                "actual_ttft_ms": "",
                "actual_itl_ms": "",
                "pred_ttft_linear_ms": float(np.polyval(coef_linear, prompt_len)),
                "pred_ttft_quad_ms": float(np.polyval(coef_quad, prompt_len)),
                "pred_itl_ms": float(np.polyval(coef_itl, prompt_len + new_tokens / 2.0)),
                "status": "ok",
            })
            try:
                input_ids = prepare_inputs(
                    tokenizer, prompt_len, config.SEED + repeat * 100003 + prompt_len, device_obj
                )
                actual_ttft, actual_itl, _ = measure.ttft_itl(
                    model_obj, input_ids, new_tokens, tokenizer.eos_token_id
                )
                roofline_ttft, _, _ = ceilings.roofline_ms(
                    ceilings.prefill_flops(model_obj.config, prompt_len),
                    weights_bytes + kv_per_token * prompt_len,
                )
                decode_bytes = weights_bytes + kv_per_token * (prompt_len + new_tokens / 2.0)
                roofline_itl, _, _ = ceilings.roofline_ms(2 * params, decode_bytes)
                row.update({
                    "actual_ttft_ms": actual_ttft,
                    "actual_itl_ms": actual_itl,
                    "roofline_ttft_ms": roofline_ttft,
                    "roofline_itl_ms": roofline_itl,
                    "ttft_linear_ape": ape(actual_ttft, row["pred_ttft_linear_ms"]),
                    "ttft_quad_ape": ape(actual_ttft, row["pred_ttft_quad_ms"]),
                    "itl_ape": ape(actual_itl, row["pred_itl_ms"]),
                })
            except torch.cuda.OutOfMemoryError:
                row["status"] = "oom"
                device.clean()
            except Exception as error:
                row["status"] = f"error:{type(error).__name__}:{error}"
                device.clean()
            row.update(device.gpu_snapshot())
            io.append_row(path, row, columns())
            done.add(key)
            print(f"heldout {case_type} plen={prompt_len} n={new_tokens} rep={repeat} {row['status']}", flush=True)
            device.clean()

    eval_rows = io.read_csv(EVAL_CSV)
    valid = [row for row in eval_rows if row.get("status") == "ok"]
    summary = {}
    for field in ("ttft_linear_ape", "ttft_quad_ape", "itl_ape"):
        values = [numeric(row[field]) for row in valid if numeric(row[field]) is not None]
        if values:
            summary[field] = {
                "mape": sum(values) / len(values),
                "max_ape": max(values),
                "n": len(values),
            }
    (config.SUMMARY / "latency_model_holdout_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
