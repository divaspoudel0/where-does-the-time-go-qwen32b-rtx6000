import random

import torch

from . import config

_PUBLIC_TEXT = "The quick brown fox jumps over the lazy dog. "


def allowed_tokens(vocab_size, special_token_ids=None):
    specials = set() if special_token_ids is None else set(special_token_ids)
    return [token for token in range(vocab_size) if token not in specials]


def make_input_ids(vocab_size, seq_len, seed=config.SEED, special_token_ids=None):
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    allowed = allowed_tokens(vocab_size, special_token_ids)
    if not allowed:
        raise ValueError("no allowed tokens")
    rng = random.Random(seed)
    ids = [rng.choice(allowed) for _ in range(seq_len)]
    out = torch.tensor(ids, dtype=torch.long)
    if out.numel() != seq_len:
        raise RuntimeError("unexpected realized token count")
    return out


def make_batch(vocab_size, seq_len, batch_size, seed=config.SEED, special_token_ids=None):
    rows = []
    for index in range(batch_size):
        rows.append(
            make_input_ids(
                vocab_size,
                seq_len,
                seed=seed + index * 997,
                special_token_ids=special_token_ids,
            )
        )
    return torch.stack(rows, dim=0)


def make_real_text_ids(tokenizer, seq_len, seed=config.SEED, special_token_ids=None):
    text = _PUBLIC_TEXT * ((seq_len // 8) + 4)
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if special_token_ids:
        specials = set(special_token_ids)
        token_ids = [token for token in token_ids if token not in specials]
    if len(token_ids) < seq_len:
        raise RuntimeError("public text produced too few tokens")
    rng = random.Random(seed)
    start = rng.randrange(0, len(token_ids) - seq_len + 1)
    out = torch.tensor(token_ids[start:start + seq_len], dtype=torch.long)
    if out.numel() != seq_len:
        raise RuntimeError("unexpected realized token count")
    return out
