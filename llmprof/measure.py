import torch

from . import timing


def generation_kwargs(input_ids, new_tokens, pad_token_id):
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "do_sample": False,
        "use_cache": True,
        "min_new_tokens": new_tokens,
        "max_new_tokens": new_tokens,
        "pad_token_id": pad_token_id,
    }


def verify_length(output, input_ids, new_tokens):
    if hasattr(output, "sequences"):
        output = output.sequences
    realized = output.shape[1] - input_ids.shape[1]
    if realized != new_tokens:
        raise RuntimeError(f"expected {new_tokens} new tokens, got {realized}")


def generate_once(model, input_ids, new_tokens, pad_token_id, return_dict=False):
    kwargs = generation_kwargs(input_ids, new_tokens, pad_token_id)
    if return_dict:
        kwargs["return_dict_in_generate"] = True
    with torch.inference_mode():
        output = model.generate(**kwargs)
    verify_length(output, input_ids, new_tokens)
    return output


def measure_generate(model, input_ids, new_tokens, pad_token_id):
    def call():
        return generate_once(model, input_ids, new_tokens, pad_token_id)
    total_ms, output = timing.time_call(call)
    return total_ms, output


def ttft_itl(model, input_ids, output_tokens, pad_token_id):
    ttft_ms, _ = measure_generate(model, input_ids, 1, pad_token_id)
    total_ms, _ = measure_generate(model, input_ids, output_tokens, pad_token_id)
    itl_ms = (total_ms - ttft_ms) / (output_tokens - 1)
    return ttft_ms, itl_ms, total_ms


def manual_prefill_decode(model, input_ids, output_tokens):
    with torch.inference_mode():
        prefill_output = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=True)
        past = prefill_output.past_key_values
        current = prefill_output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    def decode_call():
        nonlocal past, current
        with torch.inference_mode():
            for _ in range(output_tokens - 1):
                step = model(input_ids=current, past_key_values=past, use_cache=True)
                past = step.past_key_values
                current = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        return past
    prefill_ms, _ = timing.time_call(lambda: model(
        input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=True
    ))
    decode_ms, past = timing.time_call(decode_call)
    return prefill_ms, decode_ms / max(1, output_tokens - 1), past
