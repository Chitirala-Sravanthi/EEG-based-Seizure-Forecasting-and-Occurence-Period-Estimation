"""Parameters, FLOPs, latency and memory with an explicit measurement protocol."""
from __future__ import annotations

import time
from typing import Dict

import numpy as np
import torch

from .model import param_table


def count_flops(model, x) -> float:
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        return float("nan")
    model.eval()
    with torch.no_grad():
        fc = FlopCounterMode(display=False)
        with fc:
            model(x)
    return float(fc.get_total_flops())


@torch.no_grad()
def latency(model, x, warmup: int = 50, runs: int = 1000) -> Dict[str, float]:
    model.eval()
    dev = x.device
    for _ in range(warmup):
        model(x)
    times = []
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for _ in range(runs):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    t = np.array(times) * 1000
    out = dict(latency_ms_mean=float(t.mean()), latency_ms_sd=float(t.std()), latency_ms_p95=float(np.percentile(t, 95)),
               throughput_per_s=float(1000.0 / t.mean()))
    if dev.type == "cuda":
        out["peak_inference_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return out


def profile(model, cfg, device, runs: int = 1000) -> Dict:
    x = torch.randn(1, len(cfg.channels), cfg.context_samples, device=device) * 30
    model = model.to(device).eval()
    res = {"parameters": int(sum(p.numel() for p in model.parameters())),
           "param_table": param_table(model),
           "flops_per_window": count_flops(model, x)}
    res.update(latency(model, x, runs=runs))
    res["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    res["protocol"] = (f"batch size 1, one {cfg.context_sec}-s 18-channel window at {cfg.fs} Hz, "
                       f"50 warm-up passes, {runs} timed forward passes, CUDA synchronised before/after "
                       f"each pass, forward pass only (no data loading); FLOPs from torch.utils.flop_counter")
    return res
