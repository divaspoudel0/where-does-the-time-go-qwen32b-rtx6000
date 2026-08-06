"""GPU clock/temperature sampling."""

def gpu_snapshot():
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        sm = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
        mem = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)
        temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
        used = pynvml.nvmlDeviceGetMemoryInfo(h).used
        pynvml.nvmlShutdown()
        return {"sm_clock_mhz": sm, "mem_clock_mhz": mem, "temp_c": temp, "used_mem_bytes": used}
    except Exception:
        return {"sm_clock_mhz": "na", "mem_clock_mhz": "na", "temp_c": "na", "used_mem_bytes": "na"}
