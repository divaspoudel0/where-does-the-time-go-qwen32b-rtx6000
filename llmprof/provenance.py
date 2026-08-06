import os
import platform
import subprocess

import accelerate
import torch
import transformers

from . import config


def git_commit():
    env_commit = os.environ.get("GIT_COMMIT")
    if env_commit:
        return env_commit
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(config.ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def base_row():
    return {
        "run_id": config.RUN_ID,
        "git_commit": git_commit(),
        "model_id": config.MODEL_ID,
        "dtype": config.DTYPE,
        "attn_impl": config.ATTN_IMPL,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "accelerate_version": accelerate.__version__,
        "python_version": platform.python_version(),
        "cuda_version": torch.version.cuda or "none",
    }
