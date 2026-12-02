"""Command-line entry point.

Examples (Kaggle):
  python -m xgtcapses.run --stage smoke                       # 3-5 min synthetic end-to-end check
  python -m xgtcapses.run --stage catalog
  python -m xgtcapses.run --stage cache
  python -m xgtcapses.run --stage train  --protocol pi --models full --seeds 42,43,44
  python -m xgtcapses.run --stage stream --protocol pi --models full --seeds 42,43,44
  python -m xgtcapses.run --stage train  --protocol pi --models no_graph,fixed_adjacency --seeds 42
  python -m xgtcapses.run --stage final  --models full --seeds 42
  python -m xgtcapses.run --stage siena  --models full --seeds 42 --siena-root /kaggle/input/siena-scalp-eeg
  python -m xgtcapses.run --stage xai | robustness | complexity | report
Overrides:  --set max_epochs=30 --set eval_hop_sec=8
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import os
import shutil
import time

import numpy as np

from .config import ABLATIONS, BASELINES, Config
from .data import Catalog, Recording, Seizure, mark_leading


def _parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except Exception:
            out[k] = v
    return out


def make_config(args) -> Config:
    cfg = Config()
    kw = {}
    if args.chbmit_root:
        kw["chbmit_root"] = args.chbmit_root
    if args.siena_root:
        kw["siena_root"] = args.siena_root
    if args.work_dir:
        kw["work_dir"] = args.work_dir
    if args.cache_dir:
        kw["cache_dir"] = args.cache_dir
    kw.update(_parse_set(args.set))
    for k in ("scales", "seeds", "band"):
        if k in kw and isinstance(kw[k], list):
            kw[k] = tuple(kw[k])
    return cfg.with_overrides(**kw)


# ---------------------------------------------------------------------------
# synthetic data for the smoke test
# ---------------------------------------------------------------------------
def synthetic_builder(dataset: str = "chbmit", n_patients: int = 6, n_recs: int = 4, rec_h: float = 1.5):
    def build(cfg: Config) -> Catalog:
        cat = Catalog()
        for i in range(n_patients):
            pid = f"chb{i + 1:02d}" if dataset == "chbmit" else f"PN{i:02d}"
            for r in range(n_recs):
                cat.recordings.append(Recording(dataset, pid, pid, f"/synthetic/{dataset}/{pid}_{r}.edf",
                                                r * rec_h * 3600.0, rec_h * 3600.0))
            for r in (1, 3):
                on = r * rec_h * 3600.0 + 50 * 60.0 + 37 * i
                cat.seizures.append(Seizure(dataset, pid, pid, on, on + 60.0, f"/synthetic/{dataset}/{pid}_{r}.edf"))
        mark_leading(cat.seizures, cfg.leading_gap_min)
        cat.demographics = {f"chb{i + 1:02d}": {"sex": "MF"[i % 2], "age": 4.0 + 3 * i} for i in range(n_patients)}
        return cat
    return build


def synthetic_loader_factory(cat_getter):
    """Background noise + a 5-Hz rhythm on 6 channels whose amplitude grows during
    the 30 min before onset; 3-Hz high-amplitude seizures.  Already at cfg.fs."""
    def load(rec: Recording, cfg: Config) -> np.ndarray:
        seed = int(hashlib.md5(rec.path.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        n = int(rec.duration * cfg.fs)
        C = len(cfg.channels)
        x = rng.standard_normal((C, n)).astype(np.float32) * 20
        x = np.cumsum(x, axis=1) * 0.05 + x                      # some low-frequency content
        t = rec.abs_start + np.arange(n) / cfg.fs
        for s in cat_getter().seizures_of_case(rec.case):
            tau = (s.onset - t) / 60.0
            amp = np.where((tau > 0) & (tau <= 30), (30 - tau) / 30 * 25 + 10, 0.0)
            x[:6] += (amp * np.sin(2 * np.pi * 5 * t)).astype(np.float32)
            ict = (t >= s.onset) & (t <= s.offset)
            x[:, ict] += (150 * np.sin(2 * np.pi * 3 * t[ict])).astype(np.float32)
        return x
    return load


def smoke(args):
    from . import pipeline as pl
    from .report import Report
    work = args.work_dir or "/kaggle/working/xgt_smoke"
    if os.path.exists(work):
        shutil.rmtree(work)
    cfg = Config(work_dir=work, cache_dir=os.path.join(work, "cache"), context_sec=16, scales=(4, 8, 16),
                 d_model=32, n_heads=4, d_ff=64, graph_layers=1, intra_layers=1, inter_layers=1,
                 n_primary_caps=4, d_primary_caps=8, d_out_caps=4, head_hidden=32, batch_size=16,
                 max_epochs=2, patience=2, seeds=(42,), n_folds=3, interictal_gap_h=0.5, postictal_min=10,
                 stride_pre_sec=60, stride_inter_candidates_sec=120, min_inter_per_patient=30, eval_hop_sec=16,
                 num_workers=0, device="cuda")
    t0 = time.time()
    holder = {}
    cat, idx, folds = pl.stage_catalog(cfg, synthetic_builder("chbmit"))
    holder["c"] = cat
    loader = synthetic_loader_factory(lambda: holder["c"])
    x_path, cidx = pl.stage_cache(cfg, cat, idx, loader)
    models = ["full", "no_capsule", "single_task", "fixed_adjacency", "gat_tcn", "stft_transformer", "capsnet"]
    pl.stage_train(cfg, "pi", models, cfg.seeds, None, x_path, cidx)
    pl.stage_stream(cfg, "pi", models, cfg.seeds, None, cat, loader)
    pl.stage_train(cfg, "final", ["full"], cfg.seeds, None, x_path, cidx)
    sb = synthetic_builder("siena", n_patients=3)
    scat_holder = {}

    def sbuild(c):
        scat_holder["c"] = sb(c)
        return scat_holder["c"]
    sloader = synthetic_loader_factory(lambda: scat_holder["c"])
    pl.stage_siena(cfg, ["full"], cfg.seeds, loader=sloader, builder=sbuild)
    pl.stage_xai(cfg, x_path, cidx, n_per_fold=4, lime_samples=40)
    pl.stage_robustness(cfg, x_path, cidx, mc_passes=3)
    pl.stage_complexity(cfg, ["full", "gat_tcn"], runs=5)
    out = Report(cfg).run_all()
    print(f"\nSMOKE TEST FINISHED in {time.time() - t0:.0f}s -> {out}")
    with open(out) as f:
        txt = f.read()
    failed = [l for l in txt.splitlines() if "step failed" in l]
    print("report steps failed:", failed if failed else "none")


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="XGT-CapsES experiments")
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "catalog", "cache", "train", "stream", "final", "siena", "xai",
                             "robustness", "complexity", "report"])
    ap.add_argument("--protocol", default="pi", choices=["pi", "lopo"])
    ap.add_argument("--models", default="full")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--chbmit-root")
    ap.add_argument("--siena-root")
    ap.add_argument("--work-dir")
    ap.add_argument("--cache-dir")
    ap.add_argument("--set", action="append", help="config override key=value")
    args = ap.parse_args(argv)
    if args.stage == "smoke":
        return smoke(args)

    from . import pipeline as pl
    cfg = make_config(args)
    os.makedirs(cfg.work_dir, exist_ok=True)
    models = [m.strip() for m in args.models.split(",")] if args.models != "all" else list(ABLATIONS) + BASELINES
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(cfg.seeds)
    folds = [int(f) for f in args.folds.split(",")] if args.folds else None

    cat, idx, _ = pl.stage_catalog(cfg)
    if args.stage == "catalog":
        return
    x_path, cidx = pl.stage_cache(cfg, cat, idx)
    if args.stage == "cache":
        return
    if args.stage == "train":
        pl.stage_train(cfg, args.protocol, models, seeds, folds, x_path, cidx)
    elif args.stage == "stream":
        pl.stage_stream(cfg, args.protocol, models, seeds, folds, cat)
    elif args.stage == "final":
        pl.stage_train(cfg, "final", models, seeds, None, x_path, cidx)
    elif args.stage == "siena":
        pl.stage_siena(cfg, models, seeds)
    elif args.stage == "xai":
        pl.stage_xai(cfg, x_path, cidx, args.protocol, models[0], seeds, folds)
    elif args.stage == "robustness":
        pl.stage_robustness(cfg, x_path, cidx, args.protocol, models[0], seeds, folds)
    elif args.stage == "complexity":
        pl.stage_complexity(cfg, models)
    elif args.stage == "report":
        from .report import Report
        print(Report(cfg).run_all())


if __name__ == "__main__":
    main()
