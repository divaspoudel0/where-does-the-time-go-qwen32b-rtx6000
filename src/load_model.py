"""Model loading for Qwen2.5 AWQ (and non-quantized dry-run models)."""

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_id=None, dtype=None, device_map="auto"):
    """Load model + tokenizer. Returns (model, tokenizer)."""
    if model_id is None:
        model_id = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-72B-Instruct-AWQ")
    if dtype is None:
        dtype_str = os.environ.get("TORCH_DTYPE", "bfloat16")
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                 "float32": torch.float32}[dtype_str]
    # T4 has no bf16; default to fp16
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    kwargs = dict(torch_dtype=dtype, trust_remote_code=True)
    # AWQ models: try quantization config
    is_awq = "awq" in model_id.lower() or "AWQ" in model_id
    if is_awq:
        try:
            from transformers import AwqConfig
            kwargs["quantization_config"] = AwqConfig(bits=4, group_size=128)
        except Exception:
            pass
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map=device_map, **kwargs)
    except Exception as e:
        # fallback: no device_map (CPU)
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if torch.cuda.is_available():
            model = model.to("cuda")
    model.eval()
    return model, tokenizer


def model_config(model):
    return model.config


def vram_bytes():
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.memory_allocated()
