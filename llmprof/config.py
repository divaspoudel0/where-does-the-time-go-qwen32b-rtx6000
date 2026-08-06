import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"
SUMMARY = RESULTS / "summary"
ENV = RESULTS / "env"
LOGS = RESULTS / "logs"
FIGURES = ROOT / "figures"

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-32B-Instruct")
DTYPE = os.environ.get("TORCH_DTYPE", "bfloat16")
ATTN_IMPL = os.environ.get("ATTN_IMPL", "sdpa")
RUN_ID = os.environ.get("RUN_ID", "local-v2")
SEED = int(os.environ.get("V2_SEED", "20261129"))


def ensure_dirs():
    for path in (RAW, SUMMARY, ENV, LOGS, FIGURES):
        path.mkdir(parents=True, exist_ok=True)
