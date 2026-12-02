"""XGT-CapsES and the baseline models (PyTorch).

Input to every model: ``x`` of shape (B, C=18, T=context_sec*fs) in microvolts
(filtered + resampled, not normalised).  Normalisation statistics computed on
the training patients of a fold are stored as buffers and applied in
``forward`` so the same code path is used in training and streaming inference.

Pipeline of XGT-CapsES (Section 3.3 of the paper):
  1. multi-view input per 1-s patch and channel: raw samples (z-scored per
     channel) and log-STFT magnitude (Hann 128, 50 % overlap, z-scored per bin),
     each projected to d, concatenated and mapped to a node embedding by phi
  2. Graph Transformer over the 18 channel nodes of every patch with a dynamic
     k-NN cosine-similarity adjacency used as additive attention bias log(A+eps)
  3. Temporal Transformer: intra-window attention over the patch tokens of each
     window (8 s, 16 s, 60 s, hop 50 %, [CLS] pooling) and inter-window
     attention over all window tokens of all scales ([CLS] -> H_t)
  4. Capsule routing: H_t -> 16 primary capsules (16-D) -> 5 seizure-state
     capsules (16-D), dynamic routing, 3 iterations -> H_c
  5. fusion z = [H_g ; H_t ; H_c] and two heads (risk: sigmoid, occurrence: softmax)
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ABLATIONS, BASELINES, Config


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------
def sinusoid_at(pos: torch.Tensor, d: int) -> torch.Tensor:
    """Sinusoidal encodings for (possibly fractional) positions -> (len(pos), d)."""
    half = d // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=pos.device, dtype=torch.float32) / half)
    ang = pos.float().unsqueeze(1) * freq.unsqueeze(0)
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


class MHA(nn.Module):
    """Multi-head self-attention with optional additive bias (N, L, L)."""

    def __init__(self, d: int, h: int, dropout: float):
        super().__init__()
        assert d % h == 0
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias=None, need_weights=False):
        n, l, d = x.shape
        q, k, v = self.qkv(x).view(n, l, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        if bias is not None:
            att = att + bias.unsqueeze(1).to(att.dtype)
        att = att.softmax(dim=-1)
        w = att if need_weights else None
        o = (self.drop(att) @ v).transpose(1, 2).reshape(n, l, d)
        return self.out(o), w


class EncoderLayer(nn.Module):
    def __init__(self, d, h, ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MHA(d, h, dropout)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias=None, need_weights=False):
        a, w = self.attn(self.ln1(x), bias, need_weights)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.ln2(x)))
        return x, w


class Encoder(nn.Module):
    def __init__(self, n_layers, d, h, ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d, h, ff, dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)

    def forward(self, x, bias=None, need_weights=False):
        w = None
        for i, layer in enumerate(self.layers):
            x, wi = layer(x, bias, need_weights and i == len(self.layers) - 1)
            w = wi if wi is not None else w
        return self.ln(x), w


def squash(s: torch.Tensor, dim: int = -1) -> torch.Tensor:
    n2 = (s * s).sum(dim=dim, keepdim=True)
    return (n2 / (1.0 + n2)) * s / torch.sqrt(n2 + 1e-8)


class InputViews(nn.Module):
    """Normalisation buffers + raw-patch and STFT-patch features."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.C = len(cfg.channels)
        self.P = cfg.n_patches
        self.ps = cfg.patch_samples
        self.nfft = cfg.stft_nfft
        self.nb = self.nfft // 2 + 1
        self.register_buffer("raw_mu", torch.zeros(self.C))
        self.register_buffer("raw_sd", torch.ones(self.C))
        self.register_buffer("stft_mu", torch.zeros(self.nb))
        self.register_buffer("stft_sd", torch.ones(self.nb))
        self.register_buffer("hann", torch.hann_window(self.nfft), persistent=False)

    def set_norm(self, raw_mu, raw_sd, stft_mu, stft_sd):
        self.raw_mu.copy_(torch.as_tensor(raw_mu, dtype=torch.float32))
        self.raw_sd.copy_(torch.as_tensor(raw_sd, dtype=torch.float32))
        self.stft_mu.copy_(torch.as_tensor(stft_mu, dtype=torch.float32))
        self.stft_sd.copy_(torch.as_tensor(stft_sd, dtype=torch.float32))

    def stft_logmag(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T) uV -> log(1+|STFT|) per patch: (B, P, C, nb)."""
        b, c, t = x.shape
        hop = self.nfft // 2
        with torch.autocast(device_type=x.device.type, enabled=False):
            xs = F.pad(x.float().reshape(b * c, t), (0, hop))
            s = torch.stft(xs, n_fft=self.nfft, hop_length=hop, win_length=self.nfft,
                           window=self.hann, center=False, return_complex=True)
            mag = torch.log1p(s.abs())                                   # (BC, nb, F)
        frames_per_patch = self.ps // hop
        f_use = self.P * frames_per_patch
        mag = mag[..., :f_use].reshape(b, c, self.nb, self.P, frames_per_patch).mean(-1)
        return mag.permute(0, 3, 1, 2)                                    # (B, P, C, nb)

    def views(self, x: torch.Tensor, channel_mask: Optional[torch.Tensor] = None):
        """Returns normalised raw patches (B,P,C,ps) and STFT patches (B,P,C,nb)."""
        b = x.shape[0]
        xn = (x - self.raw_mu[None, :, None]) / (self.raw_sd[None, :, None] + 1e-8)
        if channel_mask is not None:
            xn = xn * channel_mask[:, :, None]
        raw = xn.reshape(b, self.C, self.P, self.ps).permute(0, 2, 1, 3)
        st = (self.stft_logmag(x) - self.stft_mu) / (self.stft_sd + 1e-8)
        if channel_mask is not None:
            st = st * channel_mask[:, None, :, None]
        return raw, st


# ---------------------------------------------------------------------------
# XGT-CapsES
# ---------------------------------------------------------------------------
class XGTCapsES(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.inp = InputViews(cfg)
        C, P = self.inp.C, self.inp.P
        n_views = int(cfg.use_raw) + int(cfg.use_stft)
        assert n_views >= 1
        self.raw_proj = nn.Linear(self.inp.ps, d) if cfg.use_raw else None
        self.stft_proj = nn.Linear(self.inp.nb, d) if cfg.use_stft else None
        self.phi = nn.Linear(d * n_views, d)
        self.ch_emb = nn.Parameter(torch.zeros(C, d))
        nn.init.normal_(self.ch_emb, std=0.02)

        # spatial module
        if cfg.graph_mode == "learned":
            self.graph = Encoder(cfg.graph_layers, d, cfg.n_heads, cfg.d_ff, cfg.dropout)
        elif cfg.graph_mode == "fixed":
            self.gcn = nn.ModuleList([nn.Linear(d, d) for _ in range(cfg.graph_layers)])
            self.gcn_ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(cfg.graph_layers)])
        elif cfg.graph_mode != "none":
            raise ValueError(cfg.graph_mode)

        # temporal module
        self.scales = tuple(cfg.scales)
        if cfg.use_temporal:
            self.intra = Encoder(cfg.intra_layers, d, cfg.n_heads, cfg.d_ff, cfg.dropout)
            self.inter = Encoder(cfg.inter_layers, d, cfg.n_heads, cfg.d_ff, cfg.dropout)
            self.cls_intra = nn.Parameter(torch.zeros(1, 1, d))
            self.cls_inter = nn.Parameter(torch.zeros(1, 1, d))
            self.scale_emb = nn.Embedding(len(self.scales), d)
            nn.init.normal_(self.cls_intra, std=0.02)
            nn.init.normal_(self.cls_inter, std=0.02)
        else:
            self.temporal_lin = nn.Linear(d, d)

        # capsules
        self.nl, self.dl = cfg.n_primary_caps, cfg.d_primary_caps
        self.nh, self.dc = cfg.n_out_caps, cfg.d_out_caps
        if cfg.use_capsule:
            assert self.nl * self.dl == d, "primary capsules must reshape H_t exactly"
            self.W = nn.Parameter(0.05 * torch.randn(self.nl, self.nh, self.dc, self.dl))
        else:
            self.caps_lin = nn.Linear(d, self.nh * self.dc)

        # fusion + heads
        dcaps = self.nh * self.dc
        if cfg.fusion == "concat":
            zdim = 2 * d + dcaps
        elif cfg.fusion == "gated":
            self.gate = nn.Linear(2 * d, d)
            zdim = d + dcaps
        elif cfg.fusion == "attention":
            self.caps_up = nn.Linear(dcaps, d)
            self.fuse_score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
            zdim = d
        else:
            raise ValueError(cfg.fusion)
        self.zdim = zdim
        hh = cfg.head_hidden
        self.risk_head = nn.Sequential(nn.Linear(zdim, hh), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(hh, 1))
        self.occ_head = nn.Sequential(nn.Linear(zdim, hh), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(hh, 5))

    # -- helpers -----------------------------------------------------------
    def _graph_bias(self, e: torch.Tensor) -> torch.Tensor:
        """Dynamic k-NN cosine adjacency -> additive bias log(A + eps); (N, C, C), float32."""
        with torch.autocast(device_type=e.device.type, enabled=False):
            return self._graph_bias_fp32(e.float())

    def _graph_bias_fp32(self, e: torch.Tensor) -> torch.Tensor:
        en = F.normalize(e, dim=-1)
        sim = en @ en.transpose(1, 2)
        k = min(self.cfg.k_neighbors + 1, sim.shape[-1])         # +1: self
        top = sim.topk(k, dim=-1).indices
        mask = torch.zeros_like(sim).scatter_(-1, top, 1.0)
        eye = torch.eye(sim.shape[-1], device=sim.device).unsqueeze(0)
        mask = torch.clamp(mask + eye, max=1.0)
        a = torch.where(mask > 0, sim.clamp(min=0.0), torch.zeros_like(sim))
        a = torch.maximum(a, eye)
        return torch.log(a + 1e-8)

    def _fixed_graph(self, raw_patches: torch.Tensor) -> torch.Tensor:
        """Correlation k-NN adjacency, symmetric normalisation (no learned attention)."""
        with torch.autocast(device_type=raw_patches.device.type, enabled=False):
            return self._fixed_graph_fp32(raw_patches.float())

    def _fixed_graph_fp32(self, raw_patches: torch.Tensor) -> torch.Tensor:
        n, c, _ = raw_patches.shape
        z = raw_patches - raw_patches.mean(-1, keepdim=True)
        z = F.normalize(z.float(), dim=-1)
        corr = (z @ z.transpose(1, 2)).abs()
        k = min(self.cfg.k_neighbors + 1, c)
        top = corr.topk(k, dim=-1).indices
        a = torch.zeros_like(corr).scatter_(-1, top, 1.0) * corr
        a = 0.5 * (a + a.transpose(1, 2)) + torch.eye(c, device=a.device)
        dinv = a.sum(-1).clamp(min=1e-6).rsqrt()
        return dinv.unsqueeze(-1) * a * dinv.unsqueeze(-2)

    def _route(self, H_t: torch.Tensor):
        """Primary capsules from H_t, r iterations of routing-by-agreement (Sabour et al. 2017)."""
        b = H_t.shape[0]
        with torch.autocast(device_type=H_t.device.type, enabled=False):
            u = squash(H_t.float().reshape(b, self.nl, self.dl))
            u_hat = torch.einsum("ijkl,bil->bijk", self.W.float(), u)          # (B, Nl, Nh, dc)
            logits_b = torch.zeros(b, self.nl, self.nh, device=H_t.device)
            for r in range(self.cfg.routing_iters):
                c = logits_b.softmax(dim=2)                                     # coupling coefficients
                v = squash((c.unsqueeze(-1) * u_hat).sum(dim=1))                # (B, Nh, dc)
                if r < self.cfg.routing_iters - 1:
                    logits_b = logits_b + (u_hat * v.unsqueeze(1)).sum(-1)      # agreement update
        return v, c

    def _windows(self, tok: torch.Tensor, w: int):
        """(B, P, d) -> (B, nW, w, d) with 50 % hop, and window centres (in patches)."""
        b, p, d = tok.shape
        if w >= p:
            return tok.unsqueeze(1), torch.tensor([(p - 1) / 2.0], device=tok.device)
        hop = max(1, w // 2)
        win = tok.unfold(1, w, hop).permute(0, 1, 3, 2)          # (B, nW, w, d)
        starts = torch.arange(win.shape[1], device=tok.device) * hop
        return win, starts.float() + (w - 1) / 2.0

    # -- forward -------------------------------------------------------------
    def forward(self, x: torch.Tensor, return_attn: bool = False,
                channel_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        b = x.shape[0]
        raw, st = self.inp.views(x, channel_mask)
        C, P, d = self.inp.C, self.inp.P, cfg.d_model
        feats = []
        if self.raw_proj is not None:
            feats.append(self.raw_proj(raw))
        if self.stft_proj is not None:
            feats.append(self.stft_proj(st))
        e = self.phi(torch.cat(feats, dim=-1)) + self.ch_emb        # (B, P, C, d)
        e = e.reshape(b * P, C, d)
        out: Dict[str, torch.Tensor] = {}

        # 1) spatial
        if cfg.graph_mode == "learned":
            bias = self._graph_bias(e)
            hg, gw = self.graph(e, bias, need_weights=return_attn)
            if return_attn:
                out["graph_attn"] = gw.reshape(b, P, cfg.n_heads, C, C)   # last layer
                out["graph_adj"] = (bias.exp() > 1e-6).float().reshape(b, P, C, C)
        elif cfg.graph_mode == "fixed":
            a = self._fixed_graph(raw.reshape(b * P, C, -1))
            hg = e
            for lin, ln in zip(self.gcn, self.gcn_ln):
                hg = hg + F.gelu(lin(a.to(hg.dtype) @ ln(hg)))
        else:
            hg = e
        nodes = hg.reshape(b, P, C, d)
        H_g = nodes.mean(dim=(1, 2))
        tok = nodes.mean(dim=2)                                       # (B, P, d)

        # 2) temporal
        if cfg.use_temporal:
            tok = tok + sinusoid_at(torch.arange(P, device=x.device), d).to(tok.dtype).unsqueeze(0)
            wtoks, centres = [], []
            for si, L in enumerate(self.scales):
                w = max(1, L // cfg.patch_sec)
                win, cen = self._windows(tok, w)
                nw, wl = win.shape[1], win.shape[2]
                seq = torch.cat([self.cls_intra.expand(b * nw, 1, d).to(win.dtype),
                                 win.reshape(b * nw, wl, d)], dim=1)
                need = return_attn and w >= P   # keep CLS->patch attention of the full window
                h, iw = self.intra(seq, need_weights=need)
                if need:
                    out["temporal_patch_attn"] = iw[:, :, 0, 1:].reshape(b, nw, cfg.n_heads, wl)[:, 0]
                wt = h[:, 0].reshape(b, nw, d) + self.scale_emb.weight[si].to(h.dtype)
                wtoks.append(wt)
                centres.append(cen)
            allw = torch.cat(wtoks, dim=1)
            cen = torch.cat(centres)
            allw = allw + sinusoid_at(cen, d).to(allw.dtype).unsqueeze(0)
            seq = torch.cat([self.cls_inter.expand(b, 1, d).to(allw.dtype), allw], dim=1)
            ht, tw = self.inter(seq, need_weights=return_attn)
            H_t = ht[:, 0]
            if return_attn:
                out["temporal_window_attn"] = tw[:, :, 0, 1:]            # (B, heads, nW)
                out["window_centres"] = cen
        else:
            H_t = self.temporal_lin(tok.mean(1))

        # 3) capsules (dynamic routing, float32)
        if cfg.use_capsule:
            v, c = self._route(H_t)
            H_c = v.reshape(b, -1).to(H_t.dtype)
            out["capsule_lengths"] = v.norm(dim=-1)
            if return_attn:
                out["capsule_coupling"] = c
                out["capsule_vectors"] = v
        else:
            H_c = self.caps_lin(H_t)

        # 4) fusion + heads
        if cfg.fusion == "concat":
            z = torch.cat([H_g, H_t, H_c], dim=-1)
        elif cfg.fusion == "gated":
            g = torch.sigmoid(self.gate(torch.cat([H_g, H_t], dim=-1)))
            z = torch.cat([g * H_g + (1 - g) * H_t, H_c], dim=-1)
        else:
            stack = torch.stack([H_g, H_t, self.caps_up(H_c)], dim=1)
            wts = self.fuse_score(stack).softmax(dim=1)
            z = (wts * stack).sum(1)
            out["fusion_weights"] = wts.squeeze(-1)
        out["logit"] = self.risk_head(z).squeeze(-1)
        out["occ_logits"] = self.occ_head(z)
        return out

    def set_norm(self, *a):
        self.inp.set_norm(*a)


# ---------------------------------------------------------------------------
# baselines (simplified re-implementations under the identical input pipeline)
# ---------------------------------------------------------------------------
class _RiskOnly(nn.Module):
    """Common wrapper: baselines predict risk only (no occurrence head)."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.inp = InputViews(cfg)

    def set_norm(self, *a):
        self.inp.set_norm(*a)

    def _pack(self, logit):
        return {"logit": logit.squeeze(-1), "occ_logits": None}


class GATTCN(_RiskOnly):
    """Graph attention over channels per patch + dilated temporal convolution
    (simplified after Ji et al. 2024 [25])."""

    def __init__(self, cfg: Config, d: int = 128):
        super().__init__(cfg)
        self.node = nn.Linear(self.inp.ps + self.inp.nb, d)
        self.gat_w = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
        self.gat_a = nn.ParameterList([nn.Parameter(0.1 * torch.randn(2 * d)) for _ in range(2)])
        self.tcn = nn.ModuleList([nn.Conv1d(d, d, 3, padding=dl, dilation=dl) for dl in (1, 2, 4)])
        self.bn = nn.ModuleList([nn.BatchNorm1d(d) for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(64, 1))

    def forward(self, x, return_attn=False, channel_mask=None):
        raw, st = self.inp.views(x, channel_mask)
        b, p, c, _ = raw.shape
        h = self.node(torch.cat([raw, st], -1)).reshape(b * p, c, -1)
        for w, a in zip(self.gat_w, self.gat_a):
            wh = w(h)
            dd = wh.shape[-1]
            e = F.leaky_relu((wh @ a[:dd]).unsqueeze(2) + (wh @ a[dd:]).unsqueeze(1), 0.2)
            h = F.elu(e.softmax(-1) @ wh) + h
        t = h.mean(1).reshape(b, p, -1).transpose(1, 2)               # (B, d, P)
        for conv, bn in zip(self.tcn, self.bn):
            t = t + F.relu(bn(conv(t)))
        return self._pack(self.head(t.mean(-1)))


class STFTTransformer(_RiskOnly):
    """Multi-resolution STFT tokens, parallel transformer branches, attention
    fusion (simplified after the multi-scale fusion-attention Transformer [24])."""

    def __init__(self, cfg: Config, d: int = 128, pools=(1, 2, 4)):
        super().__init__(cfg)
        self.pools = pools
        self.tok = nn.Linear(self.inp.C * self.inp.nb, d)
        self.branches = nn.ModuleList([Encoder(2, d, 4, 4 * d, cfg.dropout) for _ in pools])
        self.cls = nn.Parameter(0.02 * torch.randn(len(pools), 1, d))
        self.score = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(64, 1))

    def forward(self, x, return_attn=False, channel_mask=None):
        _, st = self.inp.views(x, channel_mask)
        b, p, c, nb = st.shape
        t = self.tok(st.reshape(b, p, c * nb))
        outs = []
        for i, (pool, enc) in enumerate(zip(self.pools, self.branches)):
            ti = F.avg_pool1d(t.transpose(1, 2), pool).transpose(1, 2) if pool > 1 else t
            ti = ti + sinusoid_at(torch.arange(ti.shape[1], device=x.device), ti.shape[-1]).to(ti.dtype)
            h, _ = enc(torch.cat([self.cls[i].expand(b, 1, -1).to(ti.dtype), ti], 1))
            outs.append(h[:, 0])
        s = torch.stack(outs, 1)
        z = (self.score(s).softmax(1) * s).sum(1)
        return self._pack(self.head(z))


class CapsNetBaseline(_RiskOnly):
    """Residual 1-D CNN + primary capsules + dynamic routing to 2 class capsules
    (simplified after residual capsule networks [29])."""

    def __init__(self, cfg: Config, ch: int = 64):
        super().__init__(cfg)
        c = self.inp.C
        self.stem = nn.Conv1d(c, ch, 7, stride=4, padding=3)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(ch, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
                                                   nn.Conv1d(ch, ch, 5, padding=2), nn.BatchNorm1d(ch)) for _ in range(3)])
        self.pool = nn.AdaptiveAvgPool1d(16)
        self.prim = nn.Conv1d(ch, 8 * 8, 1)                            # 8 capsule types x 8-D at 16 positions
        self.W = nn.Parameter(0.05 * torch.randn(128, 2, 16, 8))
        self.scale = nn.Parameter(torch.tensor(5.0))

    def forward(self, x, return_attn=False, channel_mask=None):
        xn = (x - self.inp.raw_mu[None, :, None]) / (self.inp.raw_sd[None, :, None] + 1e-8)
        if channel_mask is not None:
            xn = xn * channel_mask[:, :, None]
        h = F.relu(self.stem(xn))
        for blk in self.blocks:
            h = F.relu(h + blk(h))
            h = F.max_pool1d(h, 2)
        h = self.prim(self.pool(h))                                    # (B, 64, 16)
        b = h.shape[0]
        u = squash(h.reshape(b, 8, 8, 16).permute(0, 3, 1, 2).reshape(b, 128, 8).float())
        u_hat = torch.einsum("ijkl,bil->bijk", self.W.float(), u)
        lb = torch.zeros(b, 128, 2, device=x.device)
        for r in range(3):
            cc = lb.softmax(2)
            v = squash((cc.unsqueeze(-1) * u_hat).sum(1))
            if r < 2:
                lb = lb + (u_hat * v.unsqueeze(1)).sum(-1)
        ln = v.norm(dim=-1)
        return self._pack(self.scale * (ln[:, 1] - ln[:, 0]))


# ---------------------------------------------------------------------------
def build_model(cfg: Config, name: str = "full") -> nn.Module:
    if name in ABLATIONS:
        return XGTCapsES(cfg.with_overrides(**ABLATIONS[name]))
    if name == "gat_tcn":
        return GATTCN(cfg)
    if name == "stft_transformer":
        return STFTTransformer(cfg)
    if name == "capsnet":
        return CapsNetBaseline(cfg)
    raise KeyError(f"unknown model {name}; choose from {list(ABLATIONS) + BASELINES}")


def is_multitask(model: nn.Module) -> bool:
    return isinstance(model, XGTCapsES) and model.cfg.multitask


def param_table(model: nn.Module) -> list:
    """Parameters per top-level module (for the layer-by-layer table)."""
    rows = []
    for name, mod in model.named_children():
        n = sum(p.numel() for p in mod.parameters())
        rows.append({"module": name, "parameters": int(n)})
    own = sum(p.numel() for n, p in model.named_parameters(recurse=False))
    if own:
        rows.append({"module": "(direct parameters)", "parameters": int(own)})
    rows.append({"module": "TOTAL", "parameters": int(sum(p.numel() for p in model.parameters()))})
    return rows
