"""Experiment stages.  Every stage is resumable: finished runs are skipped.

Directory layout (cfg.work_dir):
  catalog/        recordings.csv, seizures.csv, sample_index.csv, catalog_summary.csv,
                  folds_pi.json, folds_lopo.json, folds_final.json, leakage_*.json, config.json
  pi/fold{k}/{model}_s{seed}/   model.pt, history.csv, train_info.json
  pi/fold{k}/stream_{model}_s{seed}.csv.gz      per-window predictions on test patients
  lopo/...        same for leave-one-patient-out
  final/fold0/... model trained on all CHB-MIT patients (2 for validation)
  siena/stream_{model}_s{seed}.csv.gz           external validation
  xai/ robustness/ complexity/ report/
"""
from __future__ import annotations

import glob
import json
import os
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

import time

from .budget import enough_time
from .cache import build_cache, cache_paths
from .config import Config
from .data import (Catalog, Recording, Seizure, build_chbmit_catalog, build_siena_catalog, load_recording)
from .labels import (build_sample_index, catalog_summary, check_leakage, make_lopo_folds,
                     make_patient_folds, save_json)


# ---------------------------------------------------------------------------
def _d(cfg: Config, *parts) -> str:
    p = os.path.join(cfg.work_dir, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def save_catalog(cat: Catalog, folder: str, prefix: str = "") -> None:
    pd.DataFrame([r.__dict__ for r in cat.recordings]).to_csv(os.path.join(folder, f"{prefix}recordings.csv"), index=False)
    pd.DataFrame([s.__dict__ for s in cat.seizures]).to_csv(os.path.join(folder, f"{prefix}seizures.csv"), index=False)
    save_json(cat.demographics, os.path.join(folder, f"{prefix}demographics.json"))


def load_catalog(folder: str, prefix: str = "") -> Catalog:
    rec = pd.read_csv(os.path.join(folder, f"{prefix}recordings.csv"))
    sz = pd.read_csv(os.path.join(folder, f"{prefix}seizures.csv"))
    cat = Catalog([Recording(**r) for r in rec.to_dict("records")],
                  [Seizure(**{**s, "leading": bool(s["leading"])}) for s in sz.to_dict("records")])
    dp = os.path.join(folder, f"{prefix}demographics.json")
    if os.path.exists(dp):
        with open(dp) as f:
            cat.demographics = json.load(f)
    return cat


def stage_catalog(cfg: Config, builder: Callable = build_chbmit_catalog, force: bool = False):
    d = _d(cfg, "catalog")
    if not force and os.path.exists(os.path.join(d, "sample_index.csv")):
        cat = load_catalog(d)
        idx = pd.read_csv(os.path.join(d, "sample_index.csv"))
        with open(os.path.join(d, "folds_pi.json")) as f:
            folds = json.load(f)
        return cat, idx, folds
    cfg.save(os.path.join(d, "config.json"))
    cat = builder(cfg)
    save_catalog(cat, d)
    idx = build_sample_index(cat, cfg, rng_seed=cfg.fold_seed)
    idx.to_csv(os.path.join(d, "sample_index.csv"), index=False)
    catalog_summary(cat, idx).to_csv(os.path.join(d, "catalog_summary.csv"), index=False)
    folds = make_patient_folds(cat, idx, cfg)
    lopo = make_lopo_folds(cat, idx, cfg)
    final = [dict(fold=0, test=[], val=folds[0]["val"], train=[p for p in cat.patients() if p not in folds[0]["val"]])]
    save_json(folds, os.path.join(d, "folds_pi.json"))
    save_json(lopo, os.path.join(d, "folds_lopo.json"))
    save_json(final, os.path.join(d, "folds_final.json"))
    save_json([check_leakage(f, idx, cat) for f in folds], os.path.join(d, "leakage_pi.json"))
    save_json([check_leakage(f, idx, cat) for f in lopo], os.path.join(d, "leakage_lopo.json"))
    if cfg.verbose:
        print(f"catalog: {len(cat.patients())} patients, {len(cat.recordings)} recordings, "
              f"{len(cat.seizures)} seizures ({sum(s.leading for s in cat.seizures)} leading), "
              f"{len(idx)} samples ({int((idx.label == 1).sum())} pre-ictal)")
        for f in folds:
            print(f"  fold {f['fold']}: test {f['test']}  val {f['val']}")
    return cat, idx, folds


def load_folds(cfg: Config, protocol: str) -> List[dict]:
    with open(os.path.join(cfg.work_dir, "catalog", f"folds_{protocol}.json")) as f:
        return json.load(f)


def stage_cache(cfg: Config, cat: Catalog, idx: pd.DataFrame, loader: Callable = load_recording):
    X, cidx = build_cache(cat, idx, cfg, "chbmit", loader=loader)
    _, x_path, _ = cache_paths(cfg, "chbmit")
    return x_path, cidx


def run_dir(cfg: Config, protocol: str, fold: int, model: str, seed: int) -> str:
    return os.path.join(cfg.work_dir, protocol, f"fold{fold}", f"{model}_s{seed}")


def stream_path(cfg: Config, protocol: str, fold: int, model: str, seed: int) -> str:
    if protocol == "siena":
        return os.path.join(cfg.work_dir, "siena", f"stream_{model}_s{seed}.csv.gz")
    return os.path.join(cfg.work_dir, protocol, f"fold{fold}", f"stream_{model}_s{seed}.csv.gz")


# ---------------------------------------------------------------------------
def stage_train(cfg: Config, protocol: str, models: Iterable[str], seeds: Iterable[int],
                folds: Optional[Iterable[int]] = None, x_path: str = None, cidx: pd.DataFrame = None):
    from .train import train_model
    all_folds = load_folds(cfg, protocol)
    sel = [f for f in all_folds if folds is None or f["fold"] in set(folds)]
    infos = []
    est = 600.0                                  # seconds; updated from finished runs
    for f in sel:
        for seed in seeds:
            for m in models:
                out = run_dir(cfg, protocol, f["fold"], m, seed)
                done = os.path.exists(os.path.join(out, "model.pt"))
                if not done and not enough_time(est, f"{protocol} fold {f['fold']} {m} seed {seed}"):
                    return pd.DataFrame(infos)
                if cfg.verbose:
                    print(f"train {protocol} fold {f['fold']} {m} seed {seed}" + (" (already trained)" if done else ""))
                _, _, info = train_model(cfg, m, f, seed, x_path, cidx, out)
                if info is None:
                    return pd.DataFrame(infos)
                infos.append(info)
                if info.get("minutes"):
                    est = max(est, 1.1 * info["minutes"] * 60.0) if done else max(est * 0.5, 1.1 * info["minutes"] * 60.0)
    return pd.DataFrame(infos)


def _load_model(cfg: Config, protocol: str, fold: int, name: str, seed: int, device):
    import torch
    from .model import build_model
    p = os.path.join(run_dir(cfg, protocol, fold, name, seed), "model.pt")
    if not os.path.exists(p):
        return None
    m = build_model(cfg, name)
    m.load_state_dict(torch.load(p, map_location="cpu"))
    return m.to(device).eval()


def stage_stream(cfg: Config, protocol: str, models: Iterable[str], seeds: Iterable[int],
                 folds: Optional[Iterable[int]] = None, cat: Catalog = None,
                 loader: Callable = load_recording):
    """Stream the test recordings of each fold once per seed with all models lacking a stream file."""
    from .evaluate import stream_recordings
    from .train import get_device
    device = get_device(cfg)
    all_folds = load_folds(cfg, protocol)
    sel = [f for f in all_folds if folds is None or f["fold"] in set(folds)]
    est_stream = 1800.0
    for f in sel:
        recs = [r for r in cat.recordings if r.patient in set(f["test"])]
        for seed in seeds:
            todo = {m: _load_model(cfg, protocol, f["fold"], m, seed, device) for m in models
                    if not os.path.exists(stream_path(cfg, protocol, f["fold"], m, seed))}
            todo = {k: v for k, v in todo.items() if v is not None}
            if not todo:
                continue
            if not enough_time(est_stream, f"streaming {protocol} fold {f['fold']} seed {seed}"):
                return
            if cfg.verbose:
                print(f"stream {protocol} fold {f['fold']} seed {seed}: {list(todo)}")
            t0 = time.time()
            df = stream_recordings(todo, recs, cat, cfg, device, loader=loader)
            _save_split_streams(df, todo, lambda m: stream_path(cfg, protocol, f["fold"], m, seed), f["fold"], seed)
            est_stream = max(600.0, 1.5 * (time.time() - t0))


def _save_split_streams(df: pd.DataFrame, models: Dict, path_fn: Callable, fold: int, seed: int) -> None:
    shared = ["patient", "case", "path", "dataset", "t_file", "t_abs", "label", "occ", "tau_min", "amax_uv", "artefact"]
    for m in models:
        cols = shared + [c for c in df.columns if c == f"p_{m}" or (c.startswith("o") and c.endswith(f"_{m}") and c[1].isdigit())]
        out = df[cols].copy()
        out["fold"] = fold
        out["seed"] = seed
        p = path_fn(m)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        out.to_csv(p, index=False, compression="gzip")


def stage_siena(cfg: Config, models: Iterable[str], seeds: Iterable[int], loader: Callable = load_recording,
                builder: Callable = build_siena_catalog):
    """External validation: models of protocol 'final' (trained on all CHB-MIT) on Siena, no retraining."""
    from .evaluate import stream_recordings
    from .train import get_device
    device = get_device(cfg)
    d = _d(cfg, "siena")
    if os.path.exists(os.path.join(d, "recordings.csv")):
        scat = load_catalog(d)
    else:
        scat = builder(cfg)
        save_catalog(scat, d)
        catalog_summary(scat).to_csv(os.path.join(d, "catalog_summary.csv"), index=False)
    for seed in seeds:
        todo = {m: _load_model(cfg, "final", 0, m, seed, device) for m in models
                if not os.path.exists(stream_path(cfg, "siena", 0, m, seed))}
        todo = {k: v for k, v in todo.items() if v is not None}
        if not todo:
            continue
        if not enough_time(2700, "Siena streaming"):
            return scat
        df = stream_recordings(todo, scat.recordings, scat, cfg, device, loader=loader)
        _save_split_streams(df, todo, lambda m: stream_path(cfg, "siena", 0, m, seed), 0, seed)
    return scat


# ---------------------------------------------------------------------------
def stage_xai(cfg: Config, x_path: str, cidx: pd.DataFrame, protocol: str = "pi", model_name: str = "full",
              seeds: Iterable[int] = (42,), folds: Optional[Iterable[int]] = None, n_per_fold: int = 64,
              lime_samples: int = 300):
    import torch
    from .train import get_device, predict_rows
    from .xai import run_xai
    device = get_device(cfg)
    d = _d(cfg, "xai")
    X = np.load(x_path, mmap_mode="r")
    rows_out = []
    for f in [f for f in load_folds(cfg, protocol) if folds is None or f["fold"] in set(folds)]:
        test = cidx[cidx.patient.isin(f["test"]) & cidx.ok]
        for seed in seeds:
            out_npz = os.path.join(d, f"{protocol}_fold{f['fold']}_{model_name}_s{seed}.npz")
            m = _load_model(cfg, protocol, f["fold"], model_name, seed, device)
            if m is None:
                continue
            if not os.path.exists(out_npz) and enough_time(1200, f"XAI fold {f['fold']} seed {seed}"):
                pre = test[test.label == 1]
                p, _ = predict_rows(m, x_path, pre, cfg, device)
                pre = pre[p >= cfg.window_threshold]                          # correctly predicted pre-ictal
                rng = np.random.default_rng(seed)
                pre = pre.iloc[np.sort(rng.choice(len(pre), size=min(n_per_fold, len(pre)), replace=False))]
                inter = test[test.label == 0]
                if len(pre) == 0 or len(inter) == 0:
                    continue
                # matched inter-ictal window of the same patient for counterfactuals
                xi_pos = [rng.choice(inter[inter.patient == p_].index.values) if (inter.patient == p_).any()
                          else rng.choice(inter.index.values) for p_ in pre.patient]
                xb = torch.from_numpy(np.asarray(X[pre.index.values], dtype=np.float32)).to(device)
                xin = torch.from_numpy(np.asarray(X[np.array(xi_pos)], dtype=np.float32)).to(device)
                base = torch.from_numpy(np.asarray(X[rng.choice(inter.index.values, size=min(64, len(inter)), replace=False)],
                                                   dtype=np.float32))
                res = {}
                for i in range(0, len(xb), 16):
                    r = run_xai(m, xb[i:i + 16], xin[i:i + 16], base, seed=seed, lime_samples=lime_samples)
                    for meth, v in r.items():
                        if meth == "_attention":
                            for k2, a in v.items():
                                if k2 != "window_centres":
                                    res.setdefault(f"att__{k2}", []).append(a)
                            continue
                        for k2, a in v.items():
                            if isinstance(a, np.ndarray):
                                res.setdefault(f"{meth}__{k2}", []).append(a)
                arrs = {k: np.concatenate(v) for k, v in res.items()}
                arrs["sample_id"] = pre.index.values
                arrs["patient"] = pre.patient.values.astype(str)
                np.savez_compressed(out_npz, **arrs)
            if not os.path.exists(out_npz):
                continue
            z = np.load(out_npz, allow_pickle=True)
            for meth in ("graph_attention", "integrated_gradients", "gradient_shap", "lime"):
                if f"{meth}__deletion_auc" not in z:
                    continue
                rows_out.append(dict(fold=f["fold"], seed=seed, method=meth, n=len(z[f"{meth}__deletion_auc"]),
                                     deletion_auc=float(z[f"{meth}__deletion_auc"].mean()),
                                     insertion_auc=float(z[f"{meth}__insertion_auc"].mean()),
                                     random_deletion_auc=float(z[f"{meth}__random_deletion_auc"].mean()),
                                     random_insertion_auc=float(z[f"{meth}__random_insertion_auc"].mean()),
                                     counterfactual_channels=float(np.mean(z[f"{meth}__counterfactual_channels"]))))
    df = pd.DataFrame(rows_out)
    if len(df):
        df.to_csv(os.path.join(d, f"xai_summary_{protocol}_{model_name}.csv"), index=False)
    return df


def stage_robustness(cfg: Config, x_path: str, cidx: pd.DataFrame, protocol: str = "pi",
                     model_name: str = "full", seeds: Iterable[int] = (42,), folds=None, mc_passes: int = 30):
    import torch
    from .robustness import evaluate_robustness
    from .train import get_device
    device = get_device(cfg)
    d = _d(cfg, "robustness")
    X = np.load(x_path, mmap_mode="r")
    allr, unc = [], []
    for f in [f for f in load_folds(cfg, protocol) if folds is None or f["fold"] in set(folds)]:
        test = cidx[cidx.patient.isin(f["test"]) & cidx.ok]
        for seed in seeds:
            m = _load_model(cfg, protocol, f["fold"], model_name, seed, device)
            if m is None:
                continue
            p_out = os.path.join(d, f"{protocol}_fold{f['fold']}_{model_name}_s{seed}.csv")
            if not os.path.exists(p_out):
                if not enough_time(1200, f"robustness fold {f['fold']} seed {seed}"):
                    break
                r = evaluate_robustness(m, X, test, cfg, device, seed=seed)
                r["fold"], r["seed"] = f["fold"], seed
                r.to_csv(p_out, index=False)
            allr.append(pd.read_csv(p_out))
            u_out = os.path.join(d, f"mcdropout_{protocol}_fold{f['fold']}_{model_name}_s{seed}.csv")
            if not os.path.exists(u_out) and enough_time(600, "MC dropout"):
                mc_dropout(m, X, test, cfg, device, mc_passes).assign(fold=f["fold"], seed=seed).to_csv(u_out, index=False)
            if os.path.exists(u_out):
                unc.append(pd.read_csv(u_out))
    rob = pd.concat(allr, ignore_index=True) if allr else pd.DataFrame()
    if len(rob):
        rob.to_csv(os.path.join(d, f"robustness_{protocol}_{model_name}.csv"), index=False)
    if unc:
        pd.concat(unc, ignore_index=True).to_csv(os.path.join(d, f"mcdropout_{protocol}_{model_name}.csv"), index=False)
    return rob


def mc_dropout(model, X, rows: pd.DataFrame, cfg: Config, device, passes: int = 30, batch: int = 64) -> pd.DataFrame:
    """Predictive mean/entropy with dropout active at inference (Monte Carlo dropout)."""
    import torch
    model.eval()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.train()
    pos = rows.index.values
    means, ents = [], []
    with torch.no_grad():
        for i in range(0, len(pos), batch):
            xb = torch.from_numpy(np.asarray(X[pos[i:i + batch]], dtype=np.float32)).to(device)
            ps = torch.stack([torch.sigmoid(model(xb)["logit"].float()) for _ in range(passes)])
            pm = ps.mean(0).clamp(1e-6, 1 - 1e-6)
            means.append(pm.cpu().numpy())
            ents.append((-(pm * pm.log() + (1 - pm) * (1 - pm).log())).cpu().numpy())
    model.eval()
    return pd.DataFrame(dict(sample_id=pos, patient=rows.patient.values, label=rows.label.values,
                             p_mean=np.concatenate(means), entropy=np.concatenate(ents)))


def stage_complexity(cfg: Config, models: Iterable[str], runs: int = 1000):
    from .complexity import profile
    from .model import build_model
    from .train import get_device
    device = get_device(cfg)
    d = _d(cfg, "complexity")
    rows = []
    for name in models:
        res = profile(build_model(cfg, name), cfg, device, runs=runs)
        pd.DataFrame(res.pop("param_table")).to_csv(os.path.join(d, f"params_{name}.csv"), index=False)
        res["model"] = name
        rows.append(res)
    df = pd.DataFrame(rows)
    # add training cost from train_info files
    infos = []
    for p in glob.glob(os.path.join(cfg.work_dir, "pi", "fold*", "*_s*", "train_info.json")):
        with open(p) as f:
            infos.append(json.load(f))
    if infos:
        ti = pd.DataFrame(infos).groupby("model")[["seconds_per_epoch", "minutes", "best_epoch", "peak_train_memory_gb"]].mean()
        df = df.merge(ti, left_on="model", right_index=True, how="left")
    df.to_csv(os.path.join(d, "complexity.csv"), index=False)
    return df
