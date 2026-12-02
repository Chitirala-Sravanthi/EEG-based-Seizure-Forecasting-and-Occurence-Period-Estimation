"""Exercise the report on synthetic prediction files (no torch)."""
import os, sys, json, tempfile, shutil, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from xgtcapses.config import Config
from xgtcapses.data import Catalog, Recording, Seizure, mark_leading
from xgtcapses.labels import build_sample_index, make_patient_folds, make_lopo_folds, label_times
from xgtcapses.pipeline import stage_catalog, load_folds, _save_split_streams, stream_path
from xgtcapses.report import Report

work = tempfile.mkdtemp()
cfg = Config(work_dir=work, cache_dir=work, n_folds=3, seeds=(42, 43), min_inter_per_patient=20, verbose=False)
rng = np.random.default_rng(1)
def builder(cfg):
    cat = Catalog()
    for i in range(9):
        p = f"chb{i+1:02d}"
        for h in range(12):
            cat.recordings.append(Recording("chbmit", p, p, f"/x/{p}_{h}.edf", h*3600.0, 3600.0))
        for h in (7, 10):
            on = h*3600 + 1800 + rng.integers(-300, 300)
            cat.seizures.append(Seizure("chbmit", p, p, float(on), float(on+60), f"/x/{p}_{h}.edf"))
    mark_leading(cat.seizures, cfg.leading_gap_min)
    cat.demographics = {f"chb{i+1:02d}": {"sex": "MF"[i % 2], "age": float(3 + 2*i)} for i in range(9)}
    return cat
cat, idx, folds = stage_catalog(cfg, builder)
quality = {"full": 2.2, "no_graph": 1.6, "fixed_adjacency": 1.8, "single_task": 2.0, "no_capsule": 1.9, "single_scale_8s": 1.7,
           "no_multiview": 1.7, "gat_tcn": 1.5, "stft_transformer": 1.6, "capsnet": 1.4}
hop = cfg.eval_hop_sec
for protocol in ("pi", "lopo"):
    for f in load_folds(cfg, protocol)[: (3 if protocol == "pi" else 2)]:
        rows = []
        for r in [r for r in cat.recordings if r.patient in f["test"]]:
            t = np.arange(60, 3601, hop, dtype=float); ta = r.abs_start + t
            lab, occ, tau = label_times(ta, cat.seizures_of_case(r.case), cfg)
            rows.append(pd.DataFrame(dict(patient=r.patient, case=r.case, path=r.path, dataset="chbmit", t_file=t, t_abs=ta,
                                          label=lab, occ=occ, tau_min=tau, amax_uv=rng.random(len(t))*600, artefact=rng.random(len(t)) < .05)))
        base = pd.concat(rows, ignore_index=True)
        for seed in cfg.seeds:
            df = base.copy(); models = {}
            for m, q in quality.items():
                sig = np.where(df.label == 1, 1.0, -1.0) * q + rng.normal(0, 1.6, len(df))
                sm = pd.Series(sig).rolling(15, min_periods=1).mean().values * 2.5
                df[f"p_{m}"] = 1 / (1 + np.exp(-sm))
                if m not in ("single_task", "gat_tcn", "stft_transformer", "capsnet"):
                    logits = rng.normal(0, 1, (len(df), 5)); oc = df.occ.clip(lower=0).values
                    logits[np.arange(len(df)), oc] += q
                    pr = np.exp(logits); pr /= pr.sum(1, keepdims=True)
                    for k in range(5): df[f"o{k}_{m}"] = pr[:, k]
                models[m] = None
            _save_split_streams(df, models, lambda m: stream_path(cfg, protocol, f["fold"], m, seed), f["fold"], seed)
# fake xai + robustness
os.makedirs(os.path.join(work, "xai"), exist_ok=True); os.makedirs(os.path.join(work, "robustness"), exist_ok=True)
xs = []
for f in range(3):
    for s in cfg.seeds:
        arr = {}
        for meth in ("graph_attention", "integrated_gradients", "gradient_shap", "lime"):
            arr[f"{meth}__importance"] = rng.random((20, 18)) + np.linspace(1, 0, 18)
            arr[f"{meth}__deletion_auc"] = rng.random(20) * .3 + .2; arr[f"{meth}__random_deletion_auc"] = rng.random(20) * .2 + .45
            arr[f"{meth}__insertion_auc"] = rng.random(20) * .3 + .6; arr[f"{meth}__random_insertion_auc"] = rng.random(20) * .2 + .4
            arr[f"{meth}__counterfactual_channels"] = rng.integers(1, 6, 20)
            xs.append(dict(fold=f, seed=s, method=meth, n=20, deletion_auc=arr[f"{meth}__deletion_auc"].mean(), insertion_auc=arr[f"{meth}__insertion_auc"].mean(),
                           random_deletion_auc=arr[f"{meth}__random_deletion_auc"].mean(), random_insertion_auc=arr[f"{meth}__random_insertion_auc"].mean(),
                           counterfactual_channels=arr[f"{meth}__counterfactual_channels"].mean()))
        np.savez(os.path.join(work, "xai", f"pi_fold{f}_full_s{s}.npz"), **arr)
pd.DataFrame(xs).to_csv(os.path.join(work, "xai", "xai_summary_pi_full.csv"), index=False)
pd.DataFrame([dict(perturbation=k, level=l, auc=.95 - d, sensitivity=.9, specificity=.9, delta_auc=-d, fold=0, seed=42)
              for k, l, d in [("clean", None, 0), ("gaussian", 20, .004), ("gaussian", 10, .012), ("fgsm", 0.05, .05)]]).to_csv(
    os.path.join(work, "robustness", "robustness_pi_full.csv"), index=False)
for f in range(3):
    os.makedirs(os.path.join(work, "pi", f"fold{f}", "full_s42"), exist_ok=True)
    pd.DataFrame(dict(epoch=np.arange(1, 21), train_loss=np.linspace(1, .2, 20), val_loss=np.linspace(1, .35, 20), train_acc=np.linspace(.6, .97, 20),
                      val_acc=np.linspace(.6, .9, 20), val_auc=np.linspace(.7, .95, 20))).to_csv(os.path.join(work, "pi", f"fold{f}", "full_s42", "history.csv"), index=False)
rep = Report(cfg); out = rep.run_all()
fails = [l for l in rep.md if "step failed" in l]
print("FAILED STEPS:", fails)
print(sorted(os.listdir(rep.out)))
txt = open(out).read(); print(txt[:6000])
