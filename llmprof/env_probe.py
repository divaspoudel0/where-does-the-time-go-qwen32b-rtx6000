import json
import platform
import subprocess

import torch

from . import config, provenance


def command(name, args):
    result = subprocess.run(args, capture_output=True, text=True)
    return {"command": name, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def main():
    config.ensure_dirs()
    info = {
        "git_commit": provenance.git_commit(),
        "run_id": config.RUN_ID,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "model_id": config.MODEL_ID,
        "dtype": config.DTYPE,
        "attn_impl": config.ATTN_IMPL,
        "nvidia_smi": command("nvidia-smi", [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.free",
            "--format=csv,noheader",
        ]),
    }
    (config.ENV / "env.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (config.ENV / "nvidia_smi.txt").write_text(info["nvidia_smi"]["stdout"], encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
