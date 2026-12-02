# XGT-CapsES: reproducible experiment code

Code for *XGT-CapsES: An Explainable Multi-View Graph Transformer–Capsule Routing Network for Early
EEG-Based Seizure Forecasting and Occurrence-Period Estimation*.

It implements the model, the patient-independent evaluation protocol and every analysis in the results
section. All result tables and figures are produced by `xgtcapses/report.py` from the saved per-window
predictions, so each number in the paper can be traced back to a file.

## Contents

| Module | Paper section | What it does |
|---|---|---|
| `config.py` | 3, Tables 7 and 9 | every hyperparameter and protocol constant in one place |
| `data.py` | 3.3.1, 4.2 | CHB-MIT / Siena catalogues from the summary files, absolute timelines, 18 bipolar channels, band-pass, notch, resampling |
| `labels.py` | 3.3.2, 3.5 | SPH/SOP labels, occurrence classes, sample index, patient-level folds, leakage checks |
| `cache.py` | – | one-off extraction of labelled 60-s windows (float16 memmap) |
| `model.py` | 3.3.3–3.3.7, 3.3.10 | XGT-CapsES, 9 ablation variants, 3 baselines (GAT-TCN, STFT-Transformer, CapsNet) |
| `train.py` | 4.1 | AdamW, cosine schedule, early stopping on validation AUC, per-epoch history |
| `evaluate.py` | 4.5–4.12 | continuous inference on held-out recordings; all models of a fold see identical windows |
| `metrics.py` | 4.3, 3.3.7 | window metrics, occurrence MAE/RMSE, EMA + hysteresis alarms, event sensitivity, FAR/h, lead time |
| `stats.py` | 3.6, 4.15 | patient bootstrap CIs, Wilcoxon + Holm, Cliff's δ, Friedman + Nemenyi, exact McNemar, calibration, ICC, Kendall's W, Kaplan–Meier, decision curves |
| `xai.py` | 4.13 | graph/temporal attention, Integrated Gradients, GradientSHAP, LIME, deletion/insertion, counterfactuals |
| `robustness.py` | 4.18 | Gaussian noise, EMG/EOG-like artefacts, channel dropout, FGSM |
| `complexity.py` | 4.22 | parameters, FLOPs, latency, memory with the stated protocol |
| `report.py` | 4.x | all tables (`RESULTS.md`, CSV) and figures (PNG), including the hypothesis table with outcomes assigned by rule |
| `run.py` | – | command line and the synthetic `smoke` test |

## How to run (Kaggle)

1. Upload the folder that contains `xgtcapses/` as a Kaggle dataset (e.g. `xgtcapses-code`).
2. Open `run_xgtcapses_kaggle.ipynb` and add three inputs: the code, CHB-MIT, and Siena.
3. Run the **smoke test** cell first. It runs every stage on synthetic data in a few minutes.
4. Run the remaining cells in order. Every stage skips work that already exists, so the run can span several sessions.

Command-line equivalent: `python -m xgtcapses.run --stage <stage> [--protocol pi|lopo] [--models a,b] [--seeds 42,43,44] [--set key=value]`.

### What is run (by reviewer priority)

| Notebook cell | Runs | Reviewer item |
|---|---|---|
| 6: main model, patient-independent 5-fold CV + final model + Siena | 6 | P1, P5 (required) |
| 7: explainability, robustness, uncertainty, cost | 0 (inference only) | P3, P5 |
| 8: baselines GAT-TCN, STFT-Transformer, CapsNet (`RUN_BASELINES`) | 15 | P3, P4 |
| 9: ablations fixed adjacency, single task, no capsule (`RUN_ABLATIONS`, off by default) | 15 | P2 evidence (optional) |

Default model: d = 128, 4 heads, 2 layers per transformer, 8 primary capsules × 16-D → 5 capsules × 16-D,
about 1.35 M parameters. One seed (42). Each Kaggle commit stops new work at `BUDGET_H` hours and resumes
in the next commit (attach the previous version's output). The first training run prints seconds per epoch.

## Outputs (`/kaggle/working/xgt_runs`)

- `catalog/`: recordings, seizures, sample counts per patient, **exact fold assignments** (`folds_pi.json`, `folds_lopo.json`) and the leakage-check results
- `pi/fold*/…`: model weights, training history, `stream_<model>_s<seed>.csv.gz` (one row per window: label, occurrence class, time to onset, probability, occurrence probabilities)
- `siena/`: external-validation predictions
- `xai/`, `robustness/`, `complexity/`
- `report/RESULTS.md` with every table, `report/T_*.csv`, `report/F_*.png`

## Where the implementation is more specific than the current manuscript text

The manuscript should be updated so that it describes exactly what this code does:

1. **Labels.** Pre-ictal means 0 < τ ≤ 30 min before a *leading* seizure (one preceded by ≥ 30 min without seizures). The 5-min SPH is applied at event level: an alarm counts only if onset follows it by 5–35 min. Inter-ictal means ≥ 4 h from every seizure, both before and after. Eq. (13) should be rewritten accordingly.
2. **Context window.** Each prediction uses the preceding 60 s. Graph attention runs per 1-s patch. Temporal windows of 8 s, 16 s and 60 s (50 % hop) are formed *inside* that context: 14 + 6 + 1 = 21 window tokens for inter-window attention. This replaces "W = 10 consecutive windows".
3. **Graph.** k = 5 nearest neighbours plus a self-loop by cosine similarity. Negative similarities are set to 0. Bias = log(A + 10⁻⁸). A learnable channel embedding identifies each electrode.
4. **STFT.** Hann window, 128 samples, hop 64. The two frames of each 1-s patch are averaged. log(1+|S|) is z-scored per bin using training-fold statistics.
5. **Positional encoding.** Sinusoidal at patch level and at window level (using window centre times). This resolves the "[Sinusoidal / learnable]" placeholder.
6. **Model size and parameter counts.** d = 128, 4 heads, FFN 512, 2 layers each for the graph, intra-window and inter-window transformers, 8 primary capsules (16-D) → 5 seizure-state capsules (16-D), fused vector 128 + 128 + 80 = 336, heads 336→128→1 and 336→128→5, about 1.35 M parameters in total. Use `complexity/params_full.csv` for Table 6.
13. **Protocol scope.** One training seed (42). Leave-one-patient-out is not run, so remove Table 12. Ablations are optional; if they're not run, remove Table 16.
7. **Ablation "fixed adjacency".** A correlation k-NN graph with symmetric normalisation and graph convolution, with no learned attention.
8. **Baselines.** These are *simplified re-implementations* that share the identical input pipeline. Describe them that way in the paper, not as the original authors' code. DUFGNet and TSSF-CapsNet are not re-implemented. Compare against them only using their published numbers, labelled as not directly comparable.
9. **Robustness.** Reported at window level (AUC, sensitivity, specificity), not FAR/h.
10. **Siena.** 50 Hz notch. Each file is labelled on its own timeline, because the seizure lists give clock times only. With a 4-h inter-ictal gap, few Siena inter-ictal windows may exist. Report the counts in `siena/catalog_summary.csv`.
11. **Patient-specific results** (the "PS" columns of the current Table 11) are not produced by this code. Remove them, or add a separate patient-specific experiment.
12. **Window-level random split** (the original 99.8 % result) is not reproduced. Describe it only as the original protocol and explain why it was replaced.

## Citation of methods

Scaled dot-product attention: Vaswani et al. (2017). Dynamic routing: Sabour et al. (2017).
Statistical comparison: Demšar (2006). Integrated Gradients: Sundararajan et al. (2017).
SHAP: Lundberg & Lee (2017). LIME: Ribeiro et al. (2016).
