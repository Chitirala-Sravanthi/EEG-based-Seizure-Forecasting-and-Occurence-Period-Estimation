"""Central configuration for the XGT-CapsES experiments.

Every number that appears in the methodology section of the paper is defined
here, so the paper can quote this file directly.  Change values here (or pass
overrides to ``Config(**kw)``) instead of editing the other modules.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple

# 18 bipolar channels of the CHB-MIT double-banana montage (common to all cases
# that are used).  Order matters: it is the node order of the graph.
CHANNELS: List[str] = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]

# Model variants used in the ablation study.  Each entry overrides model flags.
ABLATIONS = {
    "full": {},
    "no_multiview": {"use_stft": False},            # raw view only
    "no_graph": {"graph_mode": "none"},             # no spatial module
    "fixed_adjacency": {"graph_mode": "fixed"},     # correlation graph, no learned attention
    "no_temporal": {"use_temporal": False},         # no temporal transformer
    "single_scale_8s": {"scales": (8,)},            # one temporal scale
    "no_capsule": {"use_capsule": False},           # linear layer instead of routing
    "single_task": {"multitask": False},            # risk head only
    "fusion_gated": {"fusion": "gated"},
    "fusion_attention": {"fusion": "attention"},
}

BASELINES = ["gat_tcn", "stft_transformer", "capsnet"]


@dataclass
class Config:
    # ---------------- paths ----------------
    chbmit_root: str = "/kaggle/input/seizure-epilepcy-chb-mit-eeg-dataset-pediatric/chb-mit-scalp-eeg-database-1.0.0"
    siena_root: Optional[str] = None          # folder that contains PN00, PN01, ...
    work_dir: str = "/kaggle/working/xgt_runs"
    cache_dir: str = "/kaggle/working/xgt_cache"

    # ---------------- signal ----------------
    channels: List[str] = field(default_factory=lambda: list(CHANNELS))
    fs: int = 128                    # target sampling rate (Hz)
    band: Tuple[float, float] = (0.5, 45.0)
    filter_order: int = 4            # Butterworth order, applied zero-phase
    notch_hz: float = 60.0           # CHB-MIT is US power line; Siena uses 50 Hz
    notch_hz_siena: float = 50.0
    notch_q: float = 30.0

    # ---------------- windows ----------------
    context_sec: int = 60            # length of signal seen by one prediction
    patch_sec: int = 1               # token length for graph / intra-window attention
    scales: Tuple[int, ...] = (8, 16, 60)   # temporal window lengths (s), hop = 50 %
    stft_nfft: int = 128             # Hann window, 50 % overlap

    # ---------------- labelling ----------------
    sph_min: float = 5.0             # seizure prediction horizon
    sop_min: float = 30.0            # seizure occurrence period
    preictal_min: float = 30.0       # windows with 0 < tau <= 30 min are pre-ictal
    occ_edges_min: Tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 30.0)  # classes 4,3,2,1
    interictal_gap_h: float = 4.0    # inter-ictal windows are >= 4 h from any seizure
    postictal_min: float = 30.0      # excluded after seizure offset
    leading_gap_min: float = 30.0    # seizures closer than this to the previous one are not "leading"
    min_preictal_coverage: float = 0.5   # seizure counted in event metrics if >= 50 % of its alarm window was recorded

    # ---------------- sampling of training windows ----------------
    stride_pre_sec: int = 60         # spacing of pre-ictal training samples (non-overlapping 60-s windows)
    stride_inter_candidates_sec: int = 60
    inter_per_pre: float = 1.0       # inter-ictal samples per pre-ictal sample (per patient)
    min_inter_per_patient: int = 200

    # ---------------- streaming evaluation ----------------
    eval_hop_sec: int = 4            # one prediction every 4 s on continuous recordings
    eval_batch: int = 128
    ema_alpha: float = 0.8
    tau_on: float = 0.75
    tau_off: float = 0.60
    window_threshold: float = 0.5    # for window-level confusion matrix / McNemar
    artefact_uv: float = 500.0       # failure analysis: |x| > 500 uV ...
    flat_ptp_uv: float = 5.0         # ... or peak-to-peak < 5 uV for >= 2 s

    # ---------------- model ----------------
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 512
    graph_layers: int = 2
    intra_layers: int = 2
    inter_layers: int = 2
    dropout: float = 0.2
    k_neighbors: int = 5
    n_primary_caps: int = 8          # n_primary_caps * d_primary_caps must equal d_model
    d_primary_caps: int = 16
    n_out_caps: int = 5
    d_out_caps: int = 16
    routing_iters: int = 3
    head_hidden: int = 128
    # ablation flags
    use_raw: bool = True
    use_stft: bool = True
    graph_mode: str = "learned"      # learned | fixed | none
    use_temporal: bool = True
    use_capsule: bool = True
    multitask: bool = True
    fusion: str = "concat"           # concat | gated | attention

    # ---------------- training ----------------
    lambda_occ: float = 0.5
    lr: float = 1e-4
    weight_decay: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 30
    patience: int = 7
    min_delta: float = 1e-4
    grad_clip: float = 1.0
    amp: bool = True
    num_workers: int = 2
    seeds: Tuple[int, ...] = (42,)   # add 43, 44 if GPU time allows

    # ---------------- protocol ----------------
    n_folds: int = 5
    n_val_patients: int = 2
    fold_seed: int = 2026
    merge_cases: Tuple[Tuple[str, str], ...] = (("chb21", "chb01"),)  # chb21 is chb01 recorded 1.5 years later

    # ---------------- misc ----------------
    device: str = "cuda"
    verbose: bool = True

    def with_overrides(self, **kw) -> "Config":
        d = asdict(self)
        d.update(kw)
        return Config(**d)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @staticmethod
    def load(path: str) -> "Config":
        with open(path) as f:
            d = json.load(f)
        for k in ("band", "scales", "occ_edges_min", "seeds"):
            if k in d and d[k] is not None:
                d[k] = tuple(d[k])
        if "merge_cases" in d:
            d["merge_cases"] = tuple(tuple(x) for x in d["merge_cases"])
        return Config(**d)

    # derived quantities
    @property
    def context_samples(self) -> int:
        return self.context_sec * self.fs

    @property
    def patch_samples(self) -> int:
        return self.patch_sec * self.fs

    @property
    def n_patches(self) -> int:
        return self.context_sec // self.patch_sec
