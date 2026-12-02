"""Explainability and its quantitative evaluation (Section 4.13).

Channel-level attributions for correctly predicted pre-ictal test windows:
  * graph attention   - attention received by each channel (last graph layer)
  * Integrated Gradients (Sundararajan et al. 2017), zero-normalised baseline
  * GradientSHAP      - expected gradients with inter-ictal baselines
  * LIME              - channel on/off perturbations + weighted ridge
Evaluation:
  * deletion / insertion curves (channels masked in order of attribution),
    compared with random orders
  * Spearman correlation between methods, Kendall's W across seeds / folds
  * counterfactual: smallest channel set whose replacement by an inter-ictal
    window of the same patient flips the prediction
All methods use ``channel_mask`` / channel replacement, so they apply to every model.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge


def _prob(model, x, mask=None):
    return torch.sigmoid(model(x, channel_mask=mask)["logit"].float())


@torch.no_grad()
def attention_importance(model, x: torch.Tensor) -> Optional[Dict[str, np.ndarray]]:
    out = model(x, return_attn=True)
    res = {}
    if "graph_attn" in out:
        a = out["graph_attn"].float()                  # (B, P, H, C, C) rows=query, cols=key
        res["graph_attention"] = a.mean(dim=(1, 2, 3)).cpu().numpy()   # attention received per channel (B, C)
    if "temporal_patch_attn" in out:
        res["temporal_patch"] = out["temporal_patch_attn"].float().mean(1).cpu().numpy()  # (B, P)
    if "temporal_window_attn" in out:
        res["temporal_window"] = out["temporal_window_attn"].float().mean(1).cpu().numpy()
        res["window_centres"] = out["window_centres"].cpu().numpy()
    if "capsule_lengths" in out:
        res["capsule_lengths"] = out["capsule_lengths"].float().cpu().numpy()
    return res


def integrated_gradients(model, x: torch.Tensor, steps: int = 32) -> np.ndarray:
    """Channel attribution (B, C) = sum_t |IG| with baseline = channel mean (normalised 0)."""
    base = model.inp.raw_mu[None, :, None].expand_as(x)
    out = []
    for i in range(x.shape[0]):
        xi, bi = x[i:i + 1], base[i:i + 1]
        alphas = torch.linspace(0, 1, steps, device=x.device).view(-1, 1, 1)
        path = (bi + alphas * (xi - bi)).requires_grad_(True)
        p = _prob(model, path).sum()
        g, = torch.autograd.grad(p, path)
        ig = (xi - bi) * g.mean(0, keepdim=True)
        out.append(ig.abs().sum(-1).squeeze(0).detach().cpu().numpy())
    return np.vstack(out)


def gradient_shap(model, x: torch.Tensor, baselines: torch.Tensor, n: int = 16, seed: int = 0) -> np.ndarray:
    g_ = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for i in range(x.shape[0]):
        idx = torch.randint(0, baselines.shape[0], (n,), generator=g_)
        b = baselines[idx].to(x.device)
        a = torch.rand(n, 1, 1, generator=g_).to(x.device)
        xi = x[i:i + 1].expand(n, -1, -1)
        path = (b + a * (xi - b)).requires_grad_(True)
        p = _prob(model, path).sum()
        g, = torch.autograd.grad(p, path)
        att = ((xi - b) * g).mean(0)
        out.append(att.abs().sum(-1).detach().cpu().numpy())
    return np.vstack(out)


@torch.no_grad()
def lime_channels(model, x: torch.Tensor, n_samples: int = 300, kernel_width: float = 0.25,
                  seed: int = 0, batch: int = 50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    C = x.shape[1]
    out = []
    for i in range(x.shape[0]):
        z = rng.integers(0, 2, size=(n_samples, C)).astype(np.float32)
        z[0] = 1.0
        probs = []
        for j in range(0, n_samples, batch):
            m = torch.from_numpy(z[j:j + batch]).to(x.device)
            probs.append(_prob(model, x[i:i + 1].expand(len(m), -1, -1), m).cpu().numpy())
        y = np.concatenate(probs)
        dist = 1.0 - z.mean(1)                          # fraction of channels switched off
        w = np.exp(-(dist ** 2) / kernel_width ** 2)
        reg = Ridge(alpha=1.0).fit(z, y, sample_weight=w)
        out.append(reg.coef_)
    return np.vstack(out)


@torch.no_grad()
def deletion_insertion(model, x: torch.Tensor, importance: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-sample AUC of the probability curve when channels are removed (deletion,
    lower = more faithful) or added (insertion, higher = more faithful) in the given order."""
    B, C = importance.shape
    dele = np.zeros(B)
    ins = np.zeros(B)
    xs = np.linspace(0, 1, C + 1)
    for i in range(B):
        order = np.argsort(-importance[i])
        md = torch.ones(C + 1, C, device=x.device)
        mi = torch.zeros(C + 1, C, device=x.device)
        for k in range(1, C + 1):
            md[k, order[:k]] = 0.0
            mi[k, order[:k]] = 1.0
        xi = x[i:i + 1].expand(C + 1, -1, -1)
        pd_ = _prob(model, xi, md).cpu().numpy()
        pi_ = _prob(model, xi, mi).cpu().numpy()
        dele[i] = np.trapezoid(pd_, xs) if hasattr(np, "trapezoid") else np.trapz(pd_, xs)
        ins[i] = np.trapezoid(pi_, xs) if hasattr(np, "trapezoid") else np.trapz(pi_, xs)
    return {"deletion_auc": dele, "insertion_auc": ins}


@torch.no_grad()
def counterfactual_size(model, x: torch.Tensor, x_inter: torch.Tensor, importance: np.ndarray,
                        thr: float = 0.5) -> np.ndarray:
    """Smallest number of channels (taken in attribution order) whose replacement by the
    inter-ictal window of the same patient makes p < thr.  C+1 if never flipped."""
    B, C = importance.shape
    res = np.full(B, C + 1)
    for i in range(B):
        order = np.argsort(-importance[i])
        cand = x[i:i + 1].repeat(C, 1, 1)
        for k in range(C):
            cand[k:, order[k]] = x_inter[i, order[k]]
        p = _prob(model, cand).cpu().numpy()
        hit = np.where(p < thr)[0]
        if len(hit):
            res[i] = hit[0] + 1
    return res


def run_xai(model, x: torch.Tensor, x_inter: torch.Tensor, baselines: torch.Tensor,
            n_random: int = 10, seed: int = 0, lime_samples: int = 300) -> Dict[str, dict]:
    """All attributions + faithfulness for a batch of pre-ictal windows."""
    model.eval()
    att = attention_importance(model, x)
    methods: Dict[str, np.ndarray] = {}
    if att and "graph_attention" in att:
        methods["graph_attention"] = att["graph_attention"]
    methods["integrated_gradients"] = integrated_gradients(model, x)
    methods["gradient_shap"] = gradient_shap(model, x, baselines, seed=seed)
    methods["lime"] = lime_channels(model, x, n_samples=lime_samples, seed=seed)
    rng = np.random.default_rng(seed)
    res: Dict[str, dict] = {}
    rand_del, rand_ins = [], []
    for _ in range(n_random):
        r = rng.random(methods["integrated_gradients"].shape)
        di = deletion_insertion(model, x, r)
        rand_del.append(di["deletion_auc"])
        rand_ins.append(di["insertion_auc"])
    rand_del = np.mean(rand_del, 0)
    rand_ins = np.mean(rand_ins, 0)
    ref = methods.get("graph_attention")
    for name, imp in methods.items():
        di = deletion_insertion(model, x, imp)
        cf = counterfactual_size(model, x, x_inter, imp)
        rho = np.nan
        if ref is not None and name != "graph_attention":
            rho = float(np.nanmean([spearmanr(ref[i], imp[i]).correlation for i in range(len(imp))]))
        res[name] = dict(importance=imp, deletion_auc=di["deletion_auc"], insertion_auc=di["insertion_auc"],
                         random_deletion_auc=rand_del, random_insertion_auc=rand_ins,
                         counterfactual_channels=cf, spearman_vs_graph_attention=rho)
    res["_attention"] = att or {}
    return res
