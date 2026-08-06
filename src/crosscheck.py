"""Manual-loop cross-check appended to bench_latency."""

def manual_loop(model, tokenizer, prompt_len, n_new, device):
    import time
    import torch
    from src import workloads
    special = set(tokenizer.all_special_ids) if hasattr(tokenizer, "all_special_ids") else set()
    vocab = tokenizer.vocab_size
    ids = workloads.make_input_ids(vocab, prompt_len, seed=42, special_token_ids=special)
    input_ids = ids.unsqueeze(0).to(device)
    # prefill
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(input_ids, use_cache=True)
    past = out.past_key_values
    next_tok = out.logits[:, -1, :].argmax(-1, keepdim=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    # decode
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    cur = next_tok
    for _ in range(n_new - 1):
        with torch.inference_mode():
            out = model(cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        cur = out.logits[:, -1, :].argmax(-1, keepdim=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_total_ms = (time.perf_counter() - t0) * 1000.0
    decode_ms_per_tok = decode_total_ms / max(1, n_new - 1)
    return prefill_ms, decode_ms_per_tok
