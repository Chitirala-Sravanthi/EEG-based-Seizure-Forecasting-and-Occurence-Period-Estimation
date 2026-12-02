"""Continuous (streaming) inference on held-out recordings.

Every trained model of a fold is run in ONE pass over each test recording, so
all models see exactly the same windows -> paired predictions for McNemar,
Wilcoxon and Nemenyi tests.  Output: one row per window with the shared
columns (patient, case, path, t_file, t_abs, label, occ, tau_min, amax_uv,
artefact) and per model ``p_<name>`` (+ ``o<k>_<name>`` for multitask models).
"""
from __future__ import annotations

import os
import time
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
import torch

from .config import Config
from .data import Catalog, Recording, load_recording
from .labels import label_times


@torch.no_grad()
def _window_quality(xb: torch.Tensor, cfg: Config):
    amax = xb.abs().amax(dim=(1, 2))
    seg = 2 * cfg.fs
    n = xb.shape[-1] // seg
    blk = xb[..., : n * seg].reshape(xb.shape[0], xb.shape[1], n, seg)
    ptp = blk.amax(-1) - blk.amin(-1)
    flat = (ptp < cfg.flat_ptp_uv).flatten(1).any(1)
    return amax, (amax > cfg.artefact_uv) | flat


@torch.no_grad()
def stream_recordings(models: Dict[str, torch.nn.Module], recordings: List[Recording], cat: Catalog,
                      cfg: Config, device, loader: Callable = load_recording,
                      out_path: str = None) -> pd.DataFrame:
    if out_path and os.path.exists(out_path):
        return pd.read_csv(out_path)
    for m in models.values():
        m.eval()
    ctx = cfg.context_samples
    hop = cfg.eval_hop_sec * cfg.fs
    use_amp = cfg.amp and device.type == "cuda"
    frames = []
    t0 = time.time()
    for ri, rec in enumerate(recordings):
        try:
            sig = loader(rec, cfg)
        except Exception as e:
            print(f"  skip {os.path.basename(rec.path)}: {e}")
            continue
        n = sig.shape[1]
        if n < ctx:
            continue
        ends = np.arange(ctx, n + 1, hop)
        swv = np.lib.stride_tricks.sliding_window_view(sig, ctx, axis=1)  # view, no copy
        starts = ends - ctx
        t_file = ends / cfg.fs
        t_abs = rec.abs_start + t_file
        lab, occ, tau = label_times(t_abs, cat.seizures_of_case(rec.case), cfg)
        cols = {"patient": rec.patient, "case": rec.case, "path": rec.path, "dataset": rec.dataset,
                "t_file": t_file, "t_abs": t_abs, "label": lab, "occ": occ, "tau_min": tau}
        res = {k: [] for k in ["amax_uv", "artefact"]}
        preds = {name: [] for name in models}
        occs = {name: [] for name in models}
        for i in range(0, len(ends), cfg.eval_batch):
            sel = starts[i:i + cfg.eval_batch]
            xb = torch.from_numpy(np.ascontiguousarray(swv[:, sel].transpose(1, 0, 2))).to(device)
            amax, art = _window_quality(xb, cfg)
            res["amax_uv"].append(amax.float().cpu().numpy())
            res["artefact"].append(art.cpu().numpy())
            for name, m in models.items():
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    out = m(xb)
                preds[name].append(torch.sigmoid(out["logit"].float()).cpu().numpy())
                if out.get("occ_logits") is not None:
                    occs[name].append(out["occ_logits"].float().softmax(-1).cpu().numpy())
        for k, v in res.items():
            cols[k] = np.concatenate(v)
        for name in models:
            cols[f"p_{name}"] = np.concatenate(preds[name])
            if occs[name]:
                o = np.concatenate(occs[name])
                for k in range(5):
                    cols[f"o{k}_{name}"] = o[:, k]
        frames.append(pd.DataFrame(cols))
        if cfg.verbose and (ri % 10 == 0 or ri == len(recordings) - 1):
            print(f"  stream {ri + 1}/{len(recordings)} recordings, {time.time() - t0:.0f}s")
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if out_path and len(df):
        df.to_csv(out_path, index=False, compression="gzip" if out_path.endswith(".gz") else None)
    return df


def occ_matrix(df: pd.DataFrame, name: str):
    cols = [f"o{k}_{name}" for k in range(5)]
    if not all(c in df for c in cols):
        return None
    return df[cols].values
