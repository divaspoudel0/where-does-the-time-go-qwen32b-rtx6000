import torch

from . import cache

BANDWIDTH_GB_S = 1597.0
BF16_PEAK_FLOPS = 1.0e15


def config_params(config):
    hidden = config.hidden_size
    layers = config.num_hidden_layers
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", heads)
    head_dim = getattr(config, "head_dim", hidden // heads)
    intermediate = config.intermediate_size
    vocab = config.vocab_size
    kv_dim = kv_heads * head_dim
    per_layer = 2 * hidden * hidden + 2 * hidden * kv_dim + 3 * hidden * intermediate
    return per_layer * layers + vocab * hidden


def model_bytes(model):
    total = 0
    for parameter in model.parameters():
        if parameter.numel() > 0 and not getattr(parameter, "is_meta", False):
            total += parameter.numel() * parameter.element_size()
    return total


def kv_bytes_per_token(cfg):
    return cache.theoretical_kv_bytes_per_token(cfg)


def prefill_flops(config, prompt_len):
    hidden = config.hidden_size
    layers = config.num_hidden_layers
    weights_only = 2 * config_params(config) * prompt_len
    attention = 4 * layers * prompt_len * prompt_len * hidden
    return weights_only + attention


def prefill_flops_from_params(params, prompt_len):
    return 2 * params * prompt_len


def roofline_ms(flops, bytes_moved):
    compute_ms = flops / BF16_PEAK_FLOPS * 1000.0
    bandwidth_ms = bytes_moved / (BANDWIDTH_GB_S * 1e9) * 1000.0
    return max(compute_ms, bandwidth_ms), compute_ms, bandwidth_ms
