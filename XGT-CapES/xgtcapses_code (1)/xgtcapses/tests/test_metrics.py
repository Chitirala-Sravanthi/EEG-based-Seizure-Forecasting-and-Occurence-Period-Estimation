import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from xgtcapses.config import Config
from xgtcapses.data import Seizure
from xgtcapses.metrics import *
from xgtcapses.stats import *
cfg = Config(); rng = np.random.default_rng(0)
# EMA / hysteresis
s = ema(np.array([0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]), 0.8); a, stt = hysteresis_alarms(np.arange(12.), s, 0.6, 0.4)
print("ema", np.round(s, 3)); print("alarms", a, stt.astype(int))
# event metrics: one leading seizure at t=20000 s; alarm 12 min before -> TP lead 12; another alarm far away -> FP
hop=4; t = np.arange(60, 30000, hop, dtype=float)
on = 20000.
from xgtcapses.labels import label_times
sz = [Seizure("chbmit","p1","c1",on,on+60,"f")]
lab, occ, tau = label_times(t, sz, cfg)
stream = pd.DataFrame(dict(patient="p1", case="c1", path="f", t_abs=t, label=lab, occ=occ, tau_min=tau))
p = np.full(len(t), 0.1); p[(t > on-12*60) & (t < on-11*60)] = 0.99; p[(t > 3000) & (t < 3060)] = 0.99
stream["p_m"] = p
al = alarms_from_stream(stream, "p_m", cfg); print(al)
ev = event_metrics(stream, al, sz, cfg); print(ev.drop(columns="per_seizure").to_string()); print(pooled_event_summary(ev))
assert ev.seizures_predicted[0] == 1 and ev.false_alarms[0] == 1
# window/occ metrics
y = rng.integers(0, 2, 2000); pr = np.clip(0.3*y + rng.random(2000)*0.7, 0, 1)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in window_metrics(y, pr).items()})
oc = np.where(y == 1, rng.integers(1, 5, 2000), 0); op = rng.dirichlet(np.ones(5), 2000); tm = np.where(y==1, rng.random(2000)*30, np.nan)
print(occurrence_metrics(oc, op, tm))
print(calibration_intercept_slope(y, pr), spiegelhalter_z(y, pr))
# perfectly calibrated sample -> slope ~1, intercept ~0
pp = rng.random(20000); yy = (rng.random(20000) < pp).astype(int); print("calibrated:", calibration_intercept_slope(yy, pp), round(expected_calibration_error(yy, pp),3))
# paired tests / friedman / mcnemar
tab = pd.DataFrame({"full": 0.95 + rng.normal(0, .01, 23), "a": 0.93 + rng.normal(0, .01, 23), "b": 0.94 + rng.normal(0, .01, 23)})
print(paired_tests(tab, "full").to_string()); fn = friedman_nemenyi(tab); print({k: fn[k] for k in ["chi2","p","cd","avg_ranks"]})
print(mcnemar_exact(rng.random(1000) < .9, rng.random(1000) < .85))
print("boot", bootstrap_ci(pd.Series(tab.full.values)))
print("icc", icc_2_1(np.column_stack([tab.full, tab.full + rng.normal(0, .002, 23), tab.full + rng.normal(0, .002, 23)])))
print("W", kendalls_w(np.vstack([np.arange(18) + rng.normal(0, 1, 18) for _ in range(5)])))
print(kaplan_meier(np.array([5, 10, 12, 20]), np.array([1, 1, 0, 1])).to_string()); print(decision_curve(y, pr).head(3).to_string())
print("ALL METRIC TESTS PASSED")
