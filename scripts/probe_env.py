import sys, subprocess, json, os
print("=== PROBE START ===")
print("python", sys.version)
try:
    import torch
    print("torch", torch.__version__)
    print("cuda available", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
        p = torch.cuda.get_device_properties(0)
        print("mem bytes", p.total_memory)
        print("capability", p.major, p.minor)
except Exception as e:
    print("torch err", repr(e))
for mod in ["transformers","autoawq","awq","pynvml","accelerate","numpy","pandas","matplotlib"]:
    try:
        m = __import__(mod)
        print(mod, getattr(m, "__version__", "ok"))
    except Exception as e:
        print(mod, "MISSING", repr(e))
# nvidia-smi
try:
    out = subprocess.check_output(["nvidia-smi"], text=True)
    print("NVIDIA_SMI_START")
    print(out)
    print("NVIDIA_SMI_END")
except Exception as e:
    print("nvidia-smi err", repr(e))
print("=== PROBE END ===")
