import torch

from llmprof import cache, ceilings


class Layer:
    def __init__(self):
        self.keys = torch.zeros((2, 3), dtype=torch.float16)
        self.values = torch.zeros((2, 3), dtype=torch.float16)


class Cache:
    def __init__(self):
        self.layers = [Layer(), Layer()]


class Config:
    num_hidden_layers = 64
    num_attention_heads = 32
    num_key_value_heads = 8
    hidden_size = 4096
    head_dim = 128
    intermediate_size = 11008
    vocab_size = 152064


def test_cache_tensor_bytes():
    assert cache.cache_tensor_bytes(Cache()) == 2 * 2 * (2 * 3) * 2


def test_theoretical_kv_per_token():
    assert cache.theoretical_kv_bytes_per_token(Config()) == 262144


def test_config_params_positive():
    assert ceilings.config_params(Config()) > 0
