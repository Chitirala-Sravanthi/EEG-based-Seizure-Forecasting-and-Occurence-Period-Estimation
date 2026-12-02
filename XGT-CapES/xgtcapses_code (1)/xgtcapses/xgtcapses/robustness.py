"""Robustness of window-level discrimination to noise, artefacts, channel loss
and adversarial perturbation (Section 4.18).  Applied to the cached labelled
test windows of each fold, without retraining."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .metrics import window_metrics

FRONTAL = ["FP1-F7", "FP1-F3", "FP2-F4", "FP2-F8"]


def _band_noise(shape, fs, lo, hi, gen, device):
    n = torch.randn(shape, generator=gen, device="cpu").to(device)
    spec = torch.fft.rfft(n, dim=-1)
    f = torch.fft.rfftfreq(shape[-1], 1.0 / fs).to(device)
    spec = spec * ((f >= lo) & (f <= hi)).float()
    out = torch.fft.irfft(spec, n=shape[-1], dim=-1)
    return out / (out.std(dim=-1, keepdim=True) + 1e-8)


def perturb(x: torch.Tensor, kind: str, level, fs: int, channels: List[str], gen: torch.Generator) -> torch.Tensor:
    """Returns a perturbed copy of x (B, C, T) in microvolts."""
    dev = x.device
    p_sig = x.pow(2).mean(-1, keepdim=True)
    if kind == "gaussian":
        snr = 10 ** (level / 10.0)
        noise = torch.randn(x.shape, generator=gen).to(dev)
        return x + noise * torch.sqrt(p_sig / snr)
    if kind in ("muscle", "eye"):
        frac = 0.2
        sel = (torch.rand(x.shape[0], generator=gen) < frac).to(dev).float().view(-1, 1, 1)
        if kind == "muscle":   # EMG-like 20-45 Hz, all channels, SNR 5 dB
            noise = _band_noise(x.shape, fs, 20, 45, gen, dev) * torch.sqrt(p_sig / 10 ** 0.5)
            return x + sel * noise
        # eye movement: 0.5-3 Hz on frontal channels, SNR 0 dB
        m = torch.zeros(1, x.shape[1], 1, device=dev)
        for ch in FRONTAL:
            if ch in channels:
                m[0, channels.index(ch)] = 1.0
        noise = _band_noise(x.shape, fs, 0.5, 3.0, gen, dev) * torch.sqrt(p_sig)
        return x + sel * m * noise
    if kind == "dropout":
        y = x.clone()
        for i in range(x.shape[0]):
            idx = torch.randperm(x.shape[1], generator=gen)[: int(level)]
            y[i, idx] = 0.0
        return y
    raise ValueError(kind)


def fgsm(model, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    """Fast gradient sign method; eps relative to each channel's standard deviation."""
    xa = x.clone().requires_grad_(True)
    loss = F.binary_cross_entropy_with_logits(model(xa)["logit"].float(), y.float())
    g, = torch.autograd.grad(loss, xa)
    sd = x.std(dim=-1, keepdim=True)
    return (x + eps * sd * g.sign()).detach()


PERTURBATIONS = [("clean", None), ("gaussian", 20), ("gaussian", 10), ("gaussian", 5),
                 ("muscle", "20%"), ("eye", "20%"), ("dropout", 1), ("dropout", 3),
                 ("fgsm", 0.01), ("fgsm", 0.05)]


def evaluate_robustness(model, X, rows: pd.DataFrame, cfg, device, batch: int = 64, seed: int = 0) -> pd.DataFrame:
    model.eval()
    res = []
    pos = rows.index.values
    y_all = rows.label.values
    for kind, level in PERTURBATIONS:
        gen = torch.Generator().manual_seed(seed)
        probs = []
        for i in range(0, len(pos), batch):
            xb = torch.from_numpy(np.asarray(X[pos[i:i + batch]], dtype=np.float32)).to(device)
            yb = torch.from_numpy(y_all[i:i + batch]).to(device)
            if kind == "fgsm":
                xb = fgsm(model, xb, yb, float(level))
            elif kind != "clean":
                xb = perturb(xb, kind, level, cfg.fs, cfg.channels, gen)
            with torch.no_grad():
                probs.append(torch.sigmoid(model(xb)["logit"].float()).cpu().numpy())
        p = np.concatenate(probs)
        m = window_metrics(y_all, p, cfg.window_threshold)
        res.append(dict(perturbation=kind, level=level, auc=m.get("auc"), sensitivity=m.get("sensitivity"),
                        specificity=m.get("specificity"), n=len(p)))
    df = pd.DataFrame(res)
    df["delta_auc"] = df.auc - df.auc.iloc[0]
    return df
