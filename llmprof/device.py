import os

SNAPSHOT_KEYS = [
    "sm_clock_mhz",
    "mem_clock_mhz",
    "temp_c",
    "power_w",
    "throttle_reasons",
    "other_gpu_processes",
]


def gpu_snapshot():
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        graphics = pynvml.nvmlDeviceGetGraphicsRunningProcesses(handle)
        pids = {p.pid for p in processes} | {p.pid for p in graphics}
        pids.discard(os.getpid())
        result = {
            "sm_clock_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
            "mem_clock_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM),
            "temp_c": pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
            "power_w": round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 2),
            "throttle_reasons": pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle),
            "other_gpu_processes": len(pids),
        }
        pynvml.nvmlShutdown()
        return result
    except Exception:
        return {key: "na" for key in SNAPSHOT_KEYS}


def clean():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
