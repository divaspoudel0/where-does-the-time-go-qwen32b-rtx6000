import time

import torch


def warm_up(fn, count):
    for _ in range(count):
        fn()


def time_call(fn):
    if torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end), output
    start = time.perf_counter()
    output = fn()
    return (time.perf_counter() - start) * 1000.0, output
