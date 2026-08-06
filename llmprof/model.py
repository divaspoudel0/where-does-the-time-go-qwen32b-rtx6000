import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import config

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_model():
    dtype = DTYPES[config.DTYPE]
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    kwargs = {
        "torch_dtype": dtype,
        "attn_implementation": config.ATTN_IMPL,
    }
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(config.MODEL_ID, **kwargs)
    model.eval()
    device = next(model.parameters()).device
    actual_attn = getattr(model.config, "_attn_implementation", config.ATTN_IMPL)
    return model, tokenizer, device, actual_attn
