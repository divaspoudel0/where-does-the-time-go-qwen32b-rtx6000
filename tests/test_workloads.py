import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import workloads, load_model


def test_exact_length():
    t = workloads.make_input_ids(100, 42, seed=1)
    assert t.numel() == 42
    b = workloads.make_batch(100, 7, 3, seed=2)
    assert b.shape == (3, 7)


def test_excludes_specials():
    t = workloads.make_input_ids(50, 10, seed=1, special_token_ids={0, 1})
    assert all(x not in (0, 1) for x in t.tolist())


def test_kv_formula():
    # Qwen2.5-32B: 64 layers, 8 kv heads, 128 head_dim
    class C:
        num_hidden_layers = 64
        num_key_value_heads = 8
        num_attention_heads = 32
        hidden_size = 4096
        head_dim = 128
    cfg = C()
    # replicate formula from bench_memory
    num_layers = cfg.num_hidden_layers
    num_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    bytes_per = 2
    per_tok = 2 * num_layers * num_kv_heads * head_dim * bytes_per
    assert per_tok == 262144
