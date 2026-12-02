"""Extract labelled 60-s training windows once into a float16 memmap.

The cache holds *filtered and resampled* signals (microvolts); it is shared by
all folds because normalisation statistics are fold-specific and applied later.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .config import Config
from .data import Catalog, Recording, load_recording


def cache_paths(cfg: Config, tag: str):
    d = os.path.join(cfg.cache_dir, tag)
    os.makedirs(d, exist_ok=True)
    return d, os.path.join(d, "X.f16.npy"), os.path.join(d, "index.csv")


def artefact_flags(w: np.ndarray, cfg: Config) -> tuple:
    """(max |x| in uV, artefact flag) for one window (C, T)."""
    amax = float(np.abs(w).max())
    flat = False
    seg = 2 * cfg.fs
    if w.shape[-1] >= seg:
        n = w.shape[-1] // seg
        blocks = w[:, : n * seg].reshape(w.shape[0], n, seg)
        ptp = blocks.max(-1) - blocks.min(-1)
        flat = bool((ptp < cfg.flat_ptp_uv).any())
    return amax, bool(amax > cfg.artefact_uv or flat)


def build_cache(cat: Catalog, index: pd.DataFrame, cfg: Config, tag: str,
                loader: Callable[[Recording, Config], np.ndarray] = load_recording,
                force: bool = False) -> tuple:
    """Write X (N, C, T) float16 and the index (with artefact columns)."""
    d, x_path, i_path = cache_paths(cfg, tag)
    if not force and os.path.exists(x_path) and os.path.exists(i_path):
        idx = pd.read_csv(i_path)
        if len(idx) == len(index):
            return np.load(x_path, mmap_mode="r"), idx
    n, c, t = len(index), len(cfg.channels), cfg.context_samples
    X = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float16, shape=(n, c, t))
    recs = {r.path: r for r in cat.recordings}
    amax = np.zeros(n, dtype=np.float32)
    art = np.zeros(n, dtype=bool)
    ok = np.ones(n, dtype=bool)
    t0 = time.time()
    groups = list(index.groupby("path", sort=False))
    for gi, (path, sub) in enumerate(groups):
        try:
            sig = loader(recs[path], cfg)
        except Exception as e:  # missing channels etc.
            print(f"  skip {os.path.basename(path)}: {e}")
            ok[sub.index.values] = False
            continue
        for row_i, tf in zip(sub.index.values, sub.t_file.values):
            end = int(round(tf * cfg.fs))
            beg = end - t
            if beg < 0 or end > sig.shape[1]:
                ok[row_i] = False
                continue
            w = sig[:, beg:end]
            X[row_i] = np.clip(w, -6.0e4, 6.0e4).astype(np.float16)
            amax[row_i], art[row_i] = artefact_flags(w, cfg)
        if cfg.verbose and (gi % 25 == 0 or gi == len(groups) - 1):
            print(f"  cache {tag}: {gi + 1}/{len(groups)} files, {time.time() - t0:.0f}s")
    X.flush()
    idx = index.copy()
    idx["amax_uv"] = amax
    idx["artefact"] = art
    idx["ok"] = ok
    idx.to_csv(i_path, index=False)
    return np.load(x_path, mmap_mode="r"), idx
