import torch


def tensor_bytes(tensor):
    if not torch.is_tensor(tensor):
        return 0
    return tensor.numel() * tensor.element_size()


def layer_tensors(layer):
    if hasattr(layer, "keys") and hasattr(layer, "values"):
        return [layer.keys, layer.values]
    if isinstance(layer, (tuple, list)):
        return list(layer[:2])
    return []


def cache_tensor_bytes(cache):
    if cache is None:
        return 0
    if hasattr(cache, "layers"):
        layers = cache.layers
        if isinstance(layers, dict):
            layers = layers.values()
        return sum(tensor_bytes(tensor) for layer in layers for tensor in layer_tensors(layer))
    if isinstance(cache, (tuple, list)):
        return sum(tensor_bytes(tensor) for layer in cache for tensor in layer_tensors(layer))
    return 0


def theoretical_kv_bytes_per_token(cfg):
    layers = cfg.num_hidden_layers
    kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    return 2 * layers * kv_heads * head_dim * 2
