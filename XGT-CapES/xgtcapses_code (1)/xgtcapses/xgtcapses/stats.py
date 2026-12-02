"""Statistical procedures (NumPy/SciPy only).

* patient-level bootstrap confidence intervals
* paired Wilcoxon signed-rank tests with Holm correction, Cliff's delta
* Friedman test + Nemenyi post-hoc (critical difference) across models
* exact McNemar test on paired window-level decisions
* calibration: ECE, Brier, intercept/slope (logistic recalibration), Spiegelhalter z
* ICC(2,1), coefficient of variation, Kendall's W
* Kaplan-Meier estimator and decision-curve net benefit
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as st


# ---------------------------------------------------------------------------
def bootstrap_ci(values_by_patient: Dict[str, np.ndarray] | pd.Series, stat: Callable = np.nanmean,
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Resample patients with replacement.  values: patient -> scalar (Series) ."""
    v = np.asarray(list(values_by_patient.values()) if isinstance(values_by_patient, dict)
                   else values_by_patient.values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)])
    return float(stat(v)), float(np.nanpercentile(boots, 100 * alpha / 2)), float(np.nanpercentile(boots, 100 * (1 - alpha / 2)))


def bootstrap_pooled_metric(df: pd.DataFrame, fn: Callable[[pd.DataFrame], float], group: str = "patient",
                            n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """CI of a pooled metric (e.g. AUC over all windows) by resampling patients."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(group)}
    keys = list(groups)
    point = fn(df)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(keys, len(keys), replace=True)
        try:
            boots.append(fn(pd.concat([groups[k] for k in pick], ignore_index=True)))
        except Exception:
            continue
    boots = np.array([b for b in boots if np.isfinite(b)])
    if len(boots) == 0:
        return point, np.nan, np.nan
    return float(point), float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))


def holm(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def paired_tests(table: pd.DataFrame, reference: str, higher_is_better: bool = True) -> pd.DataFrame:
    """table: rows = patients (or folds), columns = models.  Wilcoxon reference vs each other column."""
    rows = []
    for col in table.columns:
        if col == reference:
            continue
        d = table[[reference, col]].dropna()
        if len(d) < 3 or np.allclose(d[reference], d[col]):
            p, w = np.nan, np.nan
        else:
            res = st.wilcoxon(d[reference], d[col], zero_method="wilcox", alternative="two-sided")
            p, w = float(res.pvalue), float(res.statistic)
        diff = (d[reference] - d[col]).values
        rows.append(dict(comparison=f"{reference} vs {col}", n=len(d), mean_ref=float(d[reference].mean()),
                         mean_other=float(d[col].mean()), mean_diff=float(diff.mean()),
                         median_diff=float(np.median(diff)), wilcoxon_W=w, p=p,
                         cliffs_delta=cliffs_delta(d[reference].values, d[col].values)))
    out = pd.DataFrame(rows)
    if len(out):
        ok = out.p.notna()
        out.loc[ok, "p_holm"] = holm(out.loc[ok, "p"].values)
    return out


def friedman_nemenyi(table: pd.DataFrame, alpha: float = 0.05, higher_is_better: bool = True) -> Dict:
    """Friedman chi-square and Nemenyi critical difference on average ranks (Demsar 2006)."""
    d = table.dropna()
    n, k = d.shape
    if n < 2 or k < 3:
        return {"n": n, "k": k}
    chi2, p = st.friedmanchisquare(*[d[c].values for c in d.columns])
    ranks = d.rank(axis=1, ascending=not higher_is_better).mean()
    q = st.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    names = list(d.columns)
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(ranks[names[i]] - ranks[names[j]])
            z = diff / np.sqrt(k * (k + 1) / (6.0 * n))
            p_pair = float(st.studentized_range.sf(z * np.sqrt(2), k, np.inf))
            pairs.append(dict(a=names[i], b=names[j], rank_diff=float(diff), significant=bool(diff > cd),
                              p_nemenyi=p_pair))
    return {"n": int(n), "k": int(k), "chi2": float(chi2), "p": float(p), "cd": float(cd),
            "avg_ranks": ranks.sort_values().to_dict(), "pairs": pairs}


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict[str, float]:
    """Exact (binomial) McNemar test on paired correctness indicators."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int((a & ~b).sum())   # a right, b wrong
    n10 = int((~a & b).sum())
    n = n01 + n10
    p = float(st.binomtest(min(n01, n10), n, 0.5).pvalue) if n > 0 else 1.0
    chi2 = (abs(n01 - n10) - 1) ** 2 / n if n > 0 else 0.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "chi2_cc": float(chi2), "p": p}


# ---------------------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_intercept_slope(y, p) -> Dict[str, float]:
    """Slope: logistic regression of y on logit(p).  Intercept: calibration-in-the-large
    (offset logit(p), slope fixed to 1).  Newton-Raphson, no extra dependencies."""
    y = np.asarray(y, dtype=float)
    lp = _logit(p)
    # slope model
    beta = np.zeros(2)
    X = np.column_stack([np.ones_like(lp), lp])
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        W = mu * (1 - mu) + 1e-9
        g = X.T @ (y - mu)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + lp)))
        step = np.sum(y - mu) / max(np.sum(mu * (1 - mu)), 1e-9)
        a += step
        if abs(step) < 1e-10:
            break
    return {"calibration_slope": float(beta[1]), "calibration_intercept": float(a)}


def spiegelhalter_z(y, p) -> Dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    num = np.sum((y - p) * (1 - 2 * p))
    den = np.sqrt(np.sum(((1 - 2 * p) ** 2) * p * (1 - p)))
    z = num / den if den > 0 else np.nan
    return {"spiegelhalter_z": float(z), "spiegelhalter_p": float(2 * st.norm.sf(abs(z))) if np.isfinite(z) else np.nan}


def icc_2_1(mat: np.ndarray) -> float:
    """ICC(2,1): two-way random, absolute agreement, single rater.  mat: subjects x raters."""
    m = np.asarray(mat, dtype=float)
    m = m[~np.isnan(m).any(1)]
    n, k = m.shape
    if n < 2 or k < 2:
        return np.nan
    grand = m.mean()
    msr = k * ((m.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((m.mean(0) - grand) ** 2).sum() / (k - 1)
    sse = ((m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + grand) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def kendalls_w(rank_matrix: np.ndarray) -> float:
    """rank_matrix: raters x items of scores (ranked internally)."""
    r = np.asarray(rank_matrix, dtype=float)
    m, n = r.shape
    if m < 2:
        return np.nan
    ranks = np.vstack([st.rankdata(row) for row in r])
    rs = ranks.sum(0)
    s = ((rs - rs.mean()) ** 2).sum()
    return float(12 * s / (m ** 2 * (n ** 3 - n)))


def kaplan_meier(times: np.ndarray, events: np.ndarray) -> pd.DataFrame:
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=bool)
    order = np.argsort(t)
    t, e = t[order], e[order]
    surv, rows, at_risk = 1.0, [dict(time=0.0, survival=1.0, at_risk=len(t))], len(t)
    for ut in np.unique(t):
        d = int(((t == ut) & e).sum())
        c = int((t == ut).sum())
        if d:
            surv *= 1 - d / at_risk
        rows.append(dict(time=float(ut), survival=surv, at_risk=at_risk))
        at_risk -= c
    return pd.DataFrame(rows)


def decision_curve(y, p, thresholds=np.arange(0.10, 0.91, 0.05)) -> pd.DataFrame:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n = len(y)
    prev = y.mean()
    rows = []
    for pt in thresholds:
        pred = p >= pt
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        w = pt / (1 - pt)
        rows.append(dict(threshold=float(pt), net_benefit=tp / n - fp / n * w,
                         alarm_always=prev - (1 - prev) * w, alarm_never=0.0))
    return pd.DataFrame(rows)


def mean_sd_ci(x: Sequence[float]) -> str:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "NA"
    m, s = x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0
    return f"{m:.3f} ± {s:.3f}"
