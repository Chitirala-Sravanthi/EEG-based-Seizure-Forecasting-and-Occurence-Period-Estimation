"""Window-level, occurrence-period and event-level metrics (NumPy only).

Event-level rules (used for sensitivity, FAR/h and lead time):
  * EMA:  p_1 = y_1,  p_t = a p_{t-1} + (1-a) y_t, reset at every recording
  * hysteresis: SAFE -> WARNING when p >= tau_on (alarm at that time);
    WARNING -> SAFE when p <= tau_off
  * a leading seizure is *predicted* if some alarm satisfies
    SPH <= onset - t_alarm <= SPH + SOP;  lead time = onset - earliest such alarm
  * an alarm is a *false alarm* if no seizure onset (leading or not) occurs in
    (t_alarm, t_alarm + SPH + SOP]
  * FAR/h = false alarms / inter-ictal hours (windows labelled inter-ictal)
  * a seizure is evaluable if >= min_preictal_coverage of its alarm window
    [onset - SPH - SOP, onset - SPH] was streamed
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, roc_auc_score)

from .config import Config

OCC_MID_MIN = {1: 25.0, 2: 15.0, 3: 7.5, 4: 2.5}


# ---------------------------------------------------------------------------
def window_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}
    pred = (p >= thr).astype(int)
    if len(y) == 0:
        return out
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update(tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn),
               accuracy=(tp + tn) / max(len(y), 1),
               sensitivity=tp / max(tp + fn, 1) if (tp + fn) else np.nan,
               specificity=tn / max(tn + fp, 1) if (tn + fp) else np.nan,
               precision=tp / max(tp + fp, 1) if (tp + fp) else np.nan)
    s, pr = out["sensitivity"], out["precision"]
    out["f1"] = 2 * s * pr / (s + pr) if np.isfinite(s) and np.isfinite(pr) and (s + pr) > 0 else np.nan
    both = len(np.unique(y)) == 2
    out["auc"] = roc_auc_score(y, p) if both else np.nan
    out["pr_auc"] = average_precision_score(y, p) if both else np.nan
    out["brier"] = float(np.mean((p - y) ** 2))
    out["ece"] = expected_calibration_error(y, p)
    return out


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_curve(y, p, n_bins: int = 10) -> pd.DataFrame:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        rows.append(dict(bin=b, lo=b / n_bins, hi=(b + 1) / n_bins, n=int(m.sum()),
                         mean_pred=float(p[m].mean()) if m.any() else np.nan,
                         frac_pos=float(y[m].mean()) if m.any() else np.nan))
    return pd.DataFrame(rows)


def occurrence_metrics(occ_true: np.ndarray, occ_prob: np.ndarray, tau_min: np.ndarray) -> Dict[str, float]:
    """Accuracy and macro-F1 over classes 0..4 (labelled windows) and MAE/RMSE of
    time-to-onset on pre-ictal windows (probability-weighted class midpoints)."""
    occ_true = np.asarray(occ_true).astype(int)
    m = occ_true >= 0
    out: Dict[str, float] = {}
    if occ_prob is None or m.sum() == 0:
        return out
    pred = occ_prob[m].argmax(1)
    out["occ_accuracy"] = float((pred == occ_true[m]).mean())
    out["occ_macro_f1"] = float(f1_score(occ_true[m], pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))
    pre = occ_true >= 1
    if pre.any():
        mids = np.array([OCC_MID_MIN[k] for k in range(1, 5)])
        w = occ_prob[pre][:, 1:5]
        tau_hat = (w * mids).sum(1) / np.maximum(w.sum(1), 1e-12)
        err = tau_hat - np.asarray(tau_min)[pre]
        out["tau_mae_min"] = float(np.mean(np.abs(err)))
        out["tau_rmse_min"] = float(np.sqrt(np.mean(err ** 2)))
        out["n_preictal"] = int(pre.sum())
        # pre-ictal-only 4-class accuracy
        out["occ_preictal_accuracy"] = float((w.argmax(1) + 1 == occ_true[pre]).mean())
    return out


def tau_hat(occ_prob: np.ndarray) -> np.ndarray:
    mids = np.array([OCC_MID_MIN[k] for k in range(1, 5)])
    w = occ_prob[:, 1:5]
    return (w * mids).sum(1) / np.maximum(w.sum(1), 1e-12)


# ---------------------------------------------------------------------------
def ema(p: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty(len(p), dtype=float)
    acc = None
    for i, v in enumerate(p):
        acc = v if acc is None else alpha * acc + (1 - alpha) * v
        out[i] = acc
    return out


def hysteresis_alarms(t: np.ndarray, s: np.ndarray, tau_on: float, tau_off: float):
    """Alarm times (entering WARNING) and the warning-state array."""
    state = False
    alarms = []
    st = np.zeros(len(s), dtype=bool)
    for i, (ti, v) in enumerate(zip(t, s)):
        if not state and v >= tau_on:
            state = True
            alarms.append(ti)
        elif state and v <= tau_off:
            state = False
        st[i] = state
    return np.array(alarms, dtype=float), st


def alarms_from_stream(df: pd.DataFrame, prob_col: str, cfg: Config,
                       alpha: Optional[float] = None, tau_on: Optional[float] = None,
                       tau_off: Optional[float] = None) -> pd.DataFrame:
    """df has one row per streamed window (columns: patient, case, path, t_abs)."""
    alpha = cfg.ema_alpha if alpha is None else alpha
    tau_on = cfg.tau_on if tau_on is None else tau_on
    tau_off = cfg.tau_off if tau_off is None else tau_off
    rows = []
    for (pat, case, path), g in df.groupby(["patient", "case", "path"], sort=False):
        g = g.sort_values("t_abs")
        s = ema(g[prob_col].values, alpha)
        al, _ = hysteresis_alarms(g.t_abs.values, s, tau_on, tau_off)
        for a in al:
            rows.append(dict(patient=pat, case=case, path=path, t_alarm=a))
    return pd.DataFrame(rows, columns=["patient", "case", "path", "t_alarm"])


def event_metrics(stream: pd.DataFrame, alarms: pd.DataFrame, seizures: List, cfg: Config,
                  hop_sec: Optional[float] = None) -> pd.DataFrame:
    """Per-patient sensitivity, FAR/h and lead times.  ``seizures`` = catalogue
    Seizure objects of the evaluated patients."""
    hop = cfg.eval_hop_sec if hop_sec is None else hop_sec
    sph, sop = cfg.sph_min * 60.0, cfg.sop_min * 60.0
    rows = []
    for pat, g in stream.groupby("patient", sort=True):
        al = alarms[alarms.patient == pat]
        inter_h = float((g.label == 0).sum()) * hop / 3600.0
        szs = [s for s in seizures if s.patient == pat]
        n_eval, n_tp, leads = 0, 0, []
        per_sz = []
        for s in szs:
            if not s.leading:
                continue
            tc = g.t_abs.values[g.case.values == s.case]
            lo, hi = s.onset - sph - sop, s.onset - sph
            cov = np.sum((tc >= lo) & (tc <= hi)) * hop / (hi - lo)
            if cov < cfg.min_preictal_coverage:
                continue
            n_eval += 1
            a = al.t_alarm.values[al.case.values == s.case]
            d = s.onset - a
            valid = a[(d >= sph) & (d <= sph + sop)]
            hit = len(valid) > 0
            lead = (s.onset - valid.min()) / 60.0 if hit else np.nan
            n_tp += int(hit)
            if hit:
                leads.append(lead)
            per_sz.append(dict(onset=s.onset, case=s.case, predicted=hit, lead_min=lead, coverage=cov))
        # false alarms
        n_fp = 0
        all_on = {c: np.array(sorted(x.onset for x in szs if x.case == c)) for c in set(g.case)}
        for c, a in zip(al.case.values, al.t_alarm.values):
            ons = all_on.get(c, np.zeros(0))
            if not np.any((ons > a) & (ons <= a + sph + sop)):
                n_fp += 1
        rows.append(dict(patient=pat, seizures_evaluable=n_eval, seizures_predicted=n_tp,
                         sensitivity=n_tp / n_eval if n_eval else np.nan,
                         false_alarms=n_fp, interictal_hours=inter_h,
                         far_h=n_fp / inter_h if inter_h > 0 else np.nan,
                         mean_lead_min=float(np.mean(leads)) if leads else np.nan,
                         median_lead_min=float(np.median(leads)) if leads else np.nan,
                         n_alarms=int(len(al)), per_seizure=per_sz))
    return pd.DataFrame(rows)


def pooled_event_summary(ev: pd.DataFrame) -> Dict[str, float]:
    tot_e = ev.seizures_evaluable.sum()
    tot_p = ev.seizures_predicted.sum()
    tot_fp = ev.false_alarms.sum()
    tot_h = ev.interictal_hours.sum()
    leads = [s["lead_min"] for lst in ev.per_seizure for s in lst if s["predicted"]]
    return dict(seizures_evaluable=int(tot_e), seizures_predicted=int(tot_p),
                sensitivity_pooled=tot_p / tot_e if tot_e else np.nan,
                far_h_pooled=tot_fp / tot_h if tot_h else np.nan,
                interictal_hours=float(tot_h), false_alarms=int(tot_fp),
                mean_lead_min=float(np.mean(leads)) if leads else np.nan,
                median_lead_min=float(np.median(leads)) if leads else np.nan,
                sensitivity_patient_mean=float(ev.sensitivity.mean()),
                far_h_patient_mean=float(ev.far_h.mean()))


def per_patient_window_metrics(stream: pd.DataFrame, prob_col: str, thr: float) -> pd.DataFrame:
    rows = []
    lab = stream[stream.label >= 0]
    for pat, g in lab.groupby("patient", sort=True):
        r = window_metrics(g.label.values, g[prob_col].values, thr)
        r["patient"] = pat
        rows.append(r)
    return pd.DataFrame(rows)
