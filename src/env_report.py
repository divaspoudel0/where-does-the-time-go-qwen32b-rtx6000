"""Environment report: GPU, versions, CPU/RAM."""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch


def run_cmd(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT, timeout=60)
    except Exception as e:
        return f"ERROR: {e}"


def collect():
    info = {}
    info["python"] = sys.version
    info["platform"] = platform.platform()
    info["torch"] = torch.__version__
    info["torch_cuda"] = torch.version.cuda
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        p = torch.cuda.get_device_properties(0)
        info["gpu_mem_bytes"] = p.total_memory
        info["gpu_capability"] = f"{p.major}.{p.minor}"
    # transformers
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except Exception as e:
        info["transformers"] = f"missing: {e}"
    # awq
    for mod in ["autoawq", "awq", "optimum", "pynvml"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "present")
        except Exception as e:
            info[mod] = f"missing: {e}"
    # cpu/ram
    info["cpu_count"] = os.cpu_count()
    try:
        import psutil
        info["ram_bytes"] = psutil.virtual_memory().total
    except Exception:
        info["ram_bytes"] = None
    # nvidia-smi
    info["nvidia_smi"] = run_cmd("nvidia-smi")
    # clocks/temp snapshot via pynvml (nvidia-smi query syntax varies by driver)
    snap = None
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        snap = {"sm_clock_mhz": pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
                "mem_clock_mhz": pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM),
                "temp_c": pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)}
        pynvml.nvmlShutdown()
    except Exception as e:
        snap = {"error": str(e)}
    info["gpu_snapshot"] = snap
    return info


def save(out_dir="results/env"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    info = collect()
    (Path(out_dir) / "env.json").write_text(json.dumps(info, indent=2, default=str))
    # nvidia-smi raw
    (Path(out_dir) / "nvidia_smi.txt").write_text(info["nvidia_smi"])
    if "gpu_snapshot" in info:
        (Path(out_dir) / "gpu_snapshot.json").write_text(json.dumps(info["gpu_snapshot"], indent=2))
    return info


if __name__ == "__main__":
    info = save()
    print(json.dumps({k: (v if not isinstance(v, str) or len(v) < 200 else v[:200]) for k, v in info.items()}, indent=2, default=str))
