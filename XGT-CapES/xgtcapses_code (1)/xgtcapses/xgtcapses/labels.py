"""Window labelling (SPH/SOP), sample index, patient-level folds, leakage checks.

Labels for a prediction made at time t (end of the 60-s context window):

    ictal      t inside [onset, offset]                         -> excluded (-1)
    post-ictal t in (offset, offset + 30 min]                   -> excluded (-1)
    pre-ictal  0 < tau <= 30 min before a *leading* seizure      -> 1
               (tau = onset - t; non-leading seizures -> excluded)
    inter-ictal >= 4 h from every seizure (before and after)     -> 0
    otherwise                                                    -> excluded (-1)

Occurrence class (Eq. 14):  0 inter-ictal, 1: 20<tau<=30, 2: 10<tau<=20,
3: 5<tau<=10, 4: 0<tau<=5 min.  The 5-min SPH is applied at event level: an
alarm is a valid warning only if the onset occurs SPH..SPH+SOP after it.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import Config
from .data import Catalog, Recording, Seizure


def label_times(t: np.ndarray, seizures: List[Seizure], cfg: Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised labels for absolute times ``t`` on one case timeline.

    Returns label (-1/0/1), occurrence class (-1..4) and tau in minutes
    (time to the next seizure onset, NaN if none)."""
    t = np.asarray(t, dtype=np.float64)
    n = t.size
    label = np.full(n, -1, dtype=np.int8)
    occ = np.full(n, -1, dtype=np.int8)
    tau_min = np.full(n, np.nan)
    if n == 0:
        return label, occ, tau_min
    if not seizures:
        label[:] = 0  # recordings without any seizure on the timeline are inter-ictal
        occ[:] = 0
        return label, occ, tau_min

    sz = sorted(seizures, key=lambda s: s.onset)
    on = np.array([s.onset for s in sz])
    off = np.array([s.offset for s in sz])
    lead = np.array([s.leading for s in sz])

    nxt = np.searchsorted(on, t, side="right")          # index of next onset (> t)
    has_next = nxt < len(on)
    nxt_c = np.minimum(nxt, len(on) - 1)
    tau = np.where(has_next, on[nxt_c] - t, np.inf)      # seconds to next onset
    tau_min = np.where(has_next, tau / 60.0, np.nan)

    prev = nxt - 1                                       # seizure with onset <= t
    has_prev = prev >= 0
    prev_c = np.maximum(prev, 0)
    # running max of offsets handles overlapping/clustered seizures
    cummax_off = np.maximum.accumulate(off)
    since_off = np.where(has_prev, t - cummax_off[prev_c], np.inf)

    ictal = has_prev & (since_off <= 0)
    postictal = has_prev & (since_off > 0) & (since_off <= cfg.postictal_min * 60.0)
    pre_zone = has_next & (tau > 0) & (tau <= cfg.preictal_min * 60.0)
    gap = cfg.interictal_gap_h * 3600.0
    inter = (since_off >= gap) & (tau >= gap)

    is_pre = pre_zone & ~ictal & ~postictal & lead[nxt_c]
    label[inter] = 0
    occ[inter] = 0
    label[is_pre] = 1
    tm = tau / 60.0
    cls = np.where(tm <= 5, 4, np.where(tm <= 10, 3, np.where(tm <= 20, 2, 1)))
    occ[is_pre] = cls[is_pre]
    return label, occ, tau_min


def candidate_times(rec: Recording, stride_sec: float, cfg: Config) -> np.ndarray:
    """End times (seconds within the file) of all full context windows."""
    start = float(cfg.context_sec)
    if rec.duration < start:
        return np.zeros(0)
    return np.arange(start, rec.duration + 1e-9, stride_sec)


def build_sample_index(cat: Catalog, cfg: Config, rng_seed: int = 0) -> pd.DataFrame:
    """Training/validation sample index (pre-ictal at stride_pre, inter-ictal subsampled)."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    for patient in cat.patients():
        pre_rows, inter_rows = [], []
        for rec in cat.recordings_of(patient):
            szs = cat.seizures_of_case(rec.case)
            for stride, kind in ((cfg.stride_pre_sec, 1), (cfg.stride_inter_candidates_sec, 0)):
                tf = candidate_times(rec, stride, cfg)
                if tf.size == 0:
                    continue
                lab, occ, tau = label_times(rec.abs_start + tf, szs, cfg)
                sel = lab == kind
                for ti, o, ta in zip(tf[sel], occ[sel], tau[sel]):
                    r = dict(patient=patient, case=rec.case, path=rec.path, dataset=rec.dataset,
                             t_file=float(ti), t_abs=float(rec.abs_start + ti), label=kind,
                             occ=int(o), tau_min=float(ta) if np.isfinite(ta) else np.nan)
                    (pre_rows if kind == 1 else inter_rows).append(r)
        n_inter = int(max(cfg.min_inter_per_patient, round(cfg.inter_per_pre * len(pre_rows))))
        if len(inter_rows) > n_inter:
            keep = rng.choice(len(inter_rows), n_inter, replace=False)
            inter_rows = [inter_rows[i] for i in sorted(keep)]
        rows.extend(pre_rows)
        rows.extend(inter_rows)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["patient", "path", "t_file"]).reset_index(drop=True)
        df["sample_id"] = np.arange(len(df))
    return df


# ---------------------------------------------------------------------------
# folds
# ---------------------------------------------------------------------------
def make_patient_folds(cat: Catalog, index: pd.DataFrame, cfg: Config) -> List[dict]:
    """Balanced patient-level k-fold assignment (deterministic given fold_seed).

    Patients are sorted by number of leading seizures and assigned greedily to
    the fold with the fewest seizures, so seizure counts are balanced.  Two
    validation patients per fold come from the non-test pool."""
    rng = np.random.default_rng(cfg.fold_seed)
    patients = cat.patients()
    n_lead = {p: sum(1 for s in cat.seizures_of(p) if s.leading) for p in patients}
    order = sorted(patients, key=lambda p: (-n_lead[p], rng.random()))
    k = cfg.n_folds
    folds = [[] for _ in range(k)]
    load = [0] * k
    for p in order:
        j = min(range(k), key=lambda i: (len(folds[i]), load[i]))
        folds[j].append(p)
        load[j] += n_lead[p]
    usable = set(index.loc[index.label == 1, "patient"]) & set(index.loc[index.label == 0, "patient"])
    out = []
    for i in range(k):
        test = sorted(folds[i])
        pool = sorted(p for p in patients if p not in test and p in usable)
        vrng = np.random.default_rng(cfg.fold_seed + 100 + i)
        val = sorted(vrng.choice(pool, size=min(cfg.n_val_patients, len(pool)), replace=False).tolist())
        train = sorted(p for p in patients if p not in test and p not in val)
        out.append(dict(fold=i, test=test, val=val, train=train,
                        test_leading_seizures=int(sum(n_lead[p] for p in test))))
    return out


def make_lopo_folds(cat: Catalog, index: pd.DataFrame, cfg: Config) -> List[dict]:
    patients = cat.patients()
    usable = set(index.loc[index.label == 1, "patient"]) & set(index.loc[index.label == 0, "patient"])
    out = []
    for i, p in enumerate(patients):
        pool = sorted(q for q in patients if q != p and q in usable)
        vrng = np.random.default_rng(cfg.fold_seed + 1000 + i)
        val = sorted(vrng.choice(pool, size=min(cfg.n_val_patients, len(pool)), replace=False).tolist())
        train = sorted(q for q in patients if q != p and q not in val)
        out.append(dict(fold=i, test=[p], val=val, train=train))
    return out


def check_leakage(fold: dict, index: pd.DataFrame, cat: Catalog) -> dict:
    """Assert that train/val/test share no patient, file or case timeline."""
    sets = {k: set(fold[k]) for k in ("train", "val", "test")}
    for a in sets:
        for b in sets:
            if a < b:
                inter = sets[a] & sets[b]
                assert not inter, f"patient overlap {a}/{b}: {inter}"
    files = {k: set(r.path for r in cat.recordings if r.patient in sets[k]) for k in sets}
    cases = {k: set(r.case for r in cat.recordings if r.patient in sets[k]) for k in sets}
    for a in sets:
        for b in sets:
            if a < b:
                assert not (files[a] & files[b]), f"file overlap {a}/{b}"
                assert not (cases[a] & cases[b]), f"case overlap {a}/{b}"
    sub = index[index.patient.isin(sets["train"] | sets["val"])]
    assert not set(sub.patient) & sets["test"]
    return {"fold": fold["fold"], "patients_disjoint": True, "files_disjoint": True,
            "cases_disjoint": True,
            "n_train_files": len(files["train"]), "n_val_files": len(files["val"]),
            "n_test_files": len(files["test"])}


def save_json(obj, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def catalog_summary(cat: Catalog, index: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Per-patient table: hours, seizures, leading seizures, sample counts."""
    rows = []
    for p in cat.patients():
        recs = cat.recordings_of(p)
        szs = cat.seizures_of(p)
        r = dict(patient=p, cases=",".join(sorted({x.case for x in recs})), n_files=len(recs),
                 hours=round(sum(x.duration for x in recs) / 3600.0, 2),
                 seizures=len(szs), leading_seizures=sum(s.leading for s in szs))
        if index is not None and len(index):
            sub = index[index.patient == p]
            r["preictal_samples"] = int((sub.label == 1).sum())
            r["interictal_samples"] = int((sub.label == 0).sum())
            for c in range(1, 5):
                r[f"occ{c}_samples"] = int((sub.occ == c).sum())
        demo = cat.demographics.get(p)
        if demo:
            r.update(demo)
        rows.append(r)
    return pd.DataFrame(rows)
