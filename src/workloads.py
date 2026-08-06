"""Synthetic input_ids of exact requested length."""

import random

import torch


def make_input_ids(vocab_size, seq_len, seed=0, special_token_ids=None):
    """Return a 1-D tensor of length seq_len sampled from [0, vocab_size).

    Special token ids (if given) are excluded. Verifies realized length.
    """
    if special_token_ids is None:
        special_token_ids = set()
    else:
        special_token_ids = set(special_token_ids)
    rng = random.Random(seed)
    allowed = [t for t in range(vocab_size) if t not in special_token_ids]
    if not allowed:
        raise ValueError("no allowed tokens")
    ids = [rng.choice(allowed) for _ in range(seq_len)]
    out = torch.tensor(ids, dtype=torch.long)
    assert out.numel() == seq_len, (out.numel(), seq_len)
    return out


def make_batch(vocab_size, seq_len, batch_size, seed=0, special_token_ids=None):
    """Return (batch_size, seq_len) tensor, each row distinct seed offset."""
    rows = []
    for b in range(batch_size):
        rows.append(make_input_ids(vocab_size, seq_len, seed=seed + b * 997, special_token_ids=special_token_ids))
    return torch.stack(rows, dim=0)
