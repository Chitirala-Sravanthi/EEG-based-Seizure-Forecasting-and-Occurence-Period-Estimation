"""Training of one model on one fold with one seed (resumable)."""
from __future__ import annotations

import json
import os
import random
import time
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from .config import Config
from .budget import time_left
from .model import build_model, is_multitask


# ---------------------------------------------------------------------------
class WindowDataset(Dataset):
    """Reads cached windows lazily (the memmap is opened inside each worker)."""

    def __init__(self, x_path: str, rows: pd.DataFrame):
        self.x_path = x_path
        self.pos = rows.index.values.astype(np.int64)     # row positions in the cache
        self.y = rows.label.values.astype(np.float32)
        self.occ = rows.occ.values.astype(np.int64)
        self._X = None

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, i):
        if self._X is None:
            self._X = np.load(self.x_path, mmap_mode="r")
        x = np.asarray(self._X[self.pos[i]], dtype=np.float32)
        return torch.from_numpy(x), torch.tensor(self.y[i]), torch.tensor(self.occ[i])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(cfg: Config) -> torch.device:
    return torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")


@torch.no_grad()
def compute_norm_stats(model, x_path: str, rows: pd.DataFrame, device, n: int = 2000, seed: int = 0):
    """Per-channel raw mean/sd and per-frequency-bin log-STFT mean/sd from training windows only."""
    X = np.load(x_path, mmap_mode="r")
    rng = np.random.default_rng(seed)
    pos = rows.index.values
    pos = np.sort(rng.choice(pos, size=min(n, len(pos)), replace=False))
    C = X.shape[1]
    s1 = np.zeros(C)
    s2 = np.zeros(C)
    cnt = 0
    f1 = None
    f2 = None
    fc = 0
    for i in range(0, len(pos), 64):
        xb = np.asarray(X[pos[i:i + 64]], dtype=np.float64)
        s1 += xb.sum(axis=(0, 2))
        s2 += (xb ** 2).sum(axis=(0, 2))
        cnt += xb.shape[0] * xb.shape[2]
        st = model.inp.stft_logmag(torch.from_numpy(xb.astype(np.float32)).to(device))  # (B,P,C,nb)
        st = st.reshape(-1, st.shape[-1]).double()
        f1 = st.sum(0) if f1 is None else f1 + st.sum(0)
        f2 = (st ** 2).sum(0) if f2 is None else f2 + (st ** 2).sum(0)
        fc += st.shape[0]
    mu = s1 / cnt
    sd = np.sqrt(np.maximum(s2 / cnt - mu ** 2, 1e-12))
    fmu = (f1 / fc).cpu().numpy()
    fsd = np.sqrt(np.maximum((f2 / fc).cpu().numpy() - fmu ** 2, 1e-12))
    return mu, sd, fmu, fsd


def _loss(out, y, occ, pos_weight, occ_w, cfg: Config, multitask: bool):
    loss = F.binary_cross_entropy_with_logits(out["logit"].float(), y, pos_weight=pos_weight)
    if multitask and out.get("occ_logits") is not None:
        m = occ >= 0
        if m.any():
            loss = loss + cfg.lambda_occ * F.cross_entropy(out["occ_logits"][m].float(), occ[m], weight=occ_w)
    return loss


@torch.no_grad()
def predict_rows(model, x_path: str, rows: pd.DataFrame, cfg: Config, device, batch: int = 128):
    """Probabilities for cached windows: (risk_prob, occ_prob (N,5) or None)."""
    model.eval()
    dl = DataLoader(WindowDataset(x_path, rows), batch_size=batch, shuffle=False,
                    num_workers=cfg.num_workers)
    ps, os_ = [], []
    for xb, _, _ in dl:
        with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == "cuda"):
            out = model(xb.to(device, non_blocking=True))
        ps.append(torch.sigmoid(out["logit"].float()).cpu().numpy())
        if out.get("occ_logits") is not None:
            os_.append(out["occ_logits"].float().softmax(-1).cpu().numpy())
    p = np.concatenate(ps) if ps else np.zeros(0)
    o = np.concatenate(os_) if os_ else None
    return p, o


def train_model(cfg: Config, model_name: str, fold: dict, seed: int, x_path: str,
                index: pd.DataFrame, out_dir: str, force: bool = False):
    """Train (or load if already trained) and return (model, history DataFrame, info dict)."""
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, "model.pt")
    device = get_device(cfg)
    set_seed(seed)
    model = build_model(cfg, model_name)
    ok = index["ok"] if "ok" in index else pd.Series(True, index=index.index)
    tr = index[index.patient.isin(fold["train"]) & ok]
    va = index[index.patient.isin(fold["val"]) & ok]
    if not force and os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.to(device).eval()
        hist = pd.read_csv(os.path.join(out_dir, "history.csv"))
        with open(os.path.join(out_dir, "train_info.json")) as f:
            info = json.load(f)
        return model, hist, info

    stats = compute_norm_stats(model.to(device), x_path, tr, device, seed=seed)
    model.set_norm(*stats)
    model.to(device)
    multitask = is_multitask(model)

    n_pos = float((tr.label == 1).sum())
    n_neg = float((tr.label == 0).sum())
    pos_weight = torch.tensor(n_neg / max(n_pos, 1.0), device=device)
    counts = np.bincount(tr.occ.clip(lower=0).values, minlength=5).astype(float)
    occ_w = counts.sum() / np.maximum(counts, 1.0) / 5.0
    occ_w = torch.tensor(occ_w / occ_w.mean(), dtype=torch.float32, device=device)

    g = torch.Generator()
    g.manual_seed(seed)
    dl = DataLoader(WindowDataset(x_path, tr), batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                    num_workers=cfg.num_workers, pin_memory=device.type == "cuda", generator=g,
                    persistent_workers=cfg.num_workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.999), eps=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    hist = []
    best_auc, best_ep, best_state, bad = -1.0, -1, None, 0
    yv = va.label.values
    t_start = time.time()
    for ep in range(1, cfg.max_epochs + 1):
        last = hist[-1]["seconds"] if hist else 120.0
        if time_left() < 1.5 * last + 120:
            print(f"    TIME BUDGET reached during {model_name} fold {fold['fold']} seed {seed} (epoch {ep}); "
                  f"run discarded, it will be retrained next session")
            return None, None, None
        model.train()
        t0 = time.time()
        tot, n, correct, gnorms = 0.0, 0, 0, []
        for xb, yb, ob in dl:
            xb, yb, ob = xb.to(device, non_blocking=True), yb.to(device), ob.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(xb)
                loss = _loss(out, yb, ob, pos_weight, occ_w, cfg, multitask)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(yb)
            n += len(yb)
            correct += ((out["logit"].detach().float() > 0) == (yb > 0.5)).sum().item()
            gnorms.append(float(gn))
        sched.step()
        # validation
        pv, ov = predict_rows(model, x_path, va, cfg, device)
        eps = 1e-7
        pw = float(pos_weight)
        v_bce = -np.mean(pw * yv * np.log(pv + eps) + (1 - yv) * np.log(1 - pv + eps))
        v_loss = v_bce
        if multitask and ov is not None:
            m = va.occ.values >= 0
            w = occ_w.cpu().numpy()
            oc = va.occ.values[m]
            v_loss += cfg.lambda_occ * float(np.sum(-w[oc] * np.log(ov[m, oc] + eps)) / np.sum(w[oc]))
        v_auc = roc_auc_score(yv, pv) if len(np.unique(yv)) == 2 else float("nan")
        v_ap = average_precision_score(yv, pv) if len(np.unique(yv)) == 2 else float("nan")
        row = dict(epoch=ep, train_loss=tot / max(n, 1), train_acc=correct / max(n, 1),
                   val_loss=v_loss, val_acc=float(np.mean((pv > 0.5) == (yv > 0.5))),
                   val_auc=v_auc, val_ap=v_ap, grad_norm=float(np.mean(gnorms)) if gnorms else float("nan"),
                   lr=opt.param_groups[0]["lr"], seconds=time.time() - t0)
        row["gen_gap"] = row["val_loss"] - row["train_loss"]
        hist.append(row)
        if cfg.verbose:
            print(f"    [{model_name} f{fold['fold']} s{seed}] ep{ep:02d} loss {row['train_loss']:.4f} "
                  f"val_loss {v_loss:.4f} val_auc {v_auc:.4f} ({row['seconds']:.0f}s)")
        if np.isfinite(v_auc) and v_auc > best_auc + cfg.min_delta:
            best_auc, best_ep, bad = v_auc, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), ckpt)
    hist = pd.DataFrame(hist)
    hist.to_csv(os.path.join(out_dir, "history.csv"), index=False)
    info = dict(model=model_name, fold=fold["fold"], seed=seed, best_epoch=best_ep, best_val_auc=best_auc,
                epochs_run=len(hist), train_windows=int(len(tr)), val_windows=int(len(va)),
                train_pos=int(n_pos), train_neg=int(n_neg), pos_weight=float(pos_weight),
                minutes=(time.time() - t_start) / 60.0,
                seconds_per_epoch=float(hist.seconds.mean()) if len(hist) else float("nan"),
                peak_train_memory_gb=(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else float("nan"),
                parameters=int(sum(p.numel() for p in model.parameters())))
    with open(os.path.join(out_dir, "train_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    model.eval()
    return model, hist, info
