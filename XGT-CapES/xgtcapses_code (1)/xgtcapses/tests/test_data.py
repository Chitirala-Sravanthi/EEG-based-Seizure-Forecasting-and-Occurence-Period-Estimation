import os, sys, tempfile, numpy as np
sys.path.insert(0, sys.argv[1])
from xgtcapses.config import Config
from xgtcapses.data import build_chbmit_catalog, parse_chbmit_summary, parse_siena_list, preprocess
from xgtcapses.labels import label_times, build_sample_index, make_patient_folds, check_leakage, catalog_summary, make_lopo_folds
from xgtcapses.cache import build_cache

root = tempfile.mkdtemp()
def mk(case, files, demo=None):
    d = os.path.join(root, case); os.makedirs(d)
    lines = ["Data Sampling Rate: 256 Hz", ""]
    for name, st, en, szs in files:
        open(os.path.join(d, name), "w").close()
        lines += [f"File Name: {name}"]
        if st: lines += [f"File Start Time: {st}", f"File End Time: {en}"]
        lines += [f"Number of Seizures in File: {len(szs)}"]
        for i,(a,b) in enumerate(szs):
            lines += [f"Seizure {i+1} Start Time: {a} seconds", f"Seizure {i+1} End Time: {b} seconds"]
        lines.append("")
    open(os.path.join(d, f"{case}-summary.txt"), "w").write("\n".join(lines))
# 8 cases; chb01 & chb21 merged; files 1h each; crosses midnight
for c in range(1, 9):
    case = f"chb{c:02d}"
    files = []
    for h in range(10):
        hh = (20 + h) % 24
        szs = [(1800, 1850)] if h in (6, 9) else []
        if c == 3 and h == 6: szs = [(1800, 1850), (2900, 2950)]  # 2nd non-leading
        files.append((f"{case}_{h:02d}.edf", f"{hh:02d}:00:00", f"{(hh+1)%24:02d}:00:00", szs))
    mk(case, files)
mk("chb21", [("chb21_01.edf", "10:00:00", "11:00:00", [(2000, 2060)])])
mk("chb24", [("chb24_01.edf", None, None, [(100, 150)]), ("chb24_02.edf", None, None, [])])
open(os.path.join(root, "SUBJECT-INFO"), "w").write("Case Gender Age\nchb01 F 11\nchb21 F 13\nchb02 M 11\n")

cfg = Config(chbmit_root=root, cache_dir=os.path.join(root, "cache"), n_folds=3, min_inter_per_patient=20, verbose=False)
cat = build_chbmit_catalog(cfg, duration_fn=lambda p: 3600.0)
print("patients", cat.patients())
r = [x for x in cat.recordings if x.case == "chb01"]
print("abs starts h:", [round(x.abs_start/3600, 1) for x in r][:6], "... midnight rollover ok:", r[4].abs_start > r[3].abs_start)
s3 = cat.seizures_of_case("chb03"); print("chb03 leading flags", [s.leading for s in s3])
print("demographics", cat.demographics)

# label checks on chb01 timeline: seizure at file6 + 1800s
sz = cat.seizures_of_case("chb01"); on = sz[0].onset
ts = np.array([on - 31*60, on - 29*60, on - 4*60, on - 7*60, on - 15*60, on - 25*60, on + 20, sz[0].offset + 10*60, on - 4.5*3600, on - 3*3600])
lab, occ, tau = label_times(ts, sz, cfg)
print("labels", lab.tolist()); print("occ   ", occ.tolist())
assert lab.tolist() == [-1, 1, 1, 1, 1, 1, -1, -1, 0, -1], lab
assert occ.tolist() == [-1, 1, 4, 3, 2, 1, -1, -1, 0, -1], occ

idx = build_sample_index(cat, cfg)
print(catalog_summary(cat, idx).to_string())
folds = make_patient_folds(cat, idx, cfg)
for f in folds: print(f["fold"], "test", f["test"], "val", f["val"], "n_train", len(f["train"])); print("  ", check_leakage(f, idx, cat))
lopo = make_lopo_folds(cat, idx, cfg); print("lopo folds", len(lopo))

# cache with fake loader
def fake_loader(rec, cfg): 
    rng = np.random.default_rng(abs(hash(rec.path)) % 2**32)
    return (rng.standard_normal((18, int(rec.duration * cfg.fs))) * 30).astype(np.float32)
sub = idx.groupby("patient").head(5)
X, ix = build_cache(cat, sub.reset_index(drop=True), cfg, "t", loader=fake_loader)
print("cache", X.shape, X.dtype, ix.ok.all(), ix.artefact.sum())

# preprocessing
x = np.random.randn(18, 256*30); y = preprocess(x, 256, cfg); print("preprocess", y.shape, y.dtype)
# siena parser
sl = """Seizures list\nPatient id: PN00\nSeizure n 1\nFile name: PN00-1.edf\nRegistration start time: 19.39.33\nRegistration end time:  20.22.58\nSeizure start time: 19.58.36\nSeizure end time: 19.59.46\n\nSeizure n 2\nFile name: PN00-2.edf\nRegistration start time: 23.50.00\nRegistration end time: 01.10.00\nStart time: 00.20.00\nEnd time: 00.21.10\n"""
p = os.path.join(root, "s.txt"); open(p, "w").write(sl); print("siena", parse_siena_list(p))
print("ALL DATA TESTS PASSED")
