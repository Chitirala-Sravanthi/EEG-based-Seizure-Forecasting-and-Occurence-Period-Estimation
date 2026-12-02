"""Dataset catalogues, EDF reading and signal preprocessing (no PyTorch needed).

CHB-MIT
    * one folder per case (chb01 ... chb24) with ``chbXX-summary.txt``
    * file start/end clock times from the summary give an absolute timeline per
      case, so pre-ictal windows can extend into the previous file
    * chb21 is chb01 recorded 1.5 years later: same *patient*, separate *case*
      timeline (``Config.merge_cases``)

Siena Scalp EEG
    * one folder per patient (PN00 ...) with ``Seizures-list-PNxx.txt``
    * referential montage at 512 Hz -> the 18 CHB-MIT bipolar channels are
      derived as differences (old 10-20 names T3/T4/T5/T6 = T7/T8/P7/P8)
    * each file is treated as an independent recording (the seizure lists only
      give clock times, not dates)
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from math import gcd
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

from .config import Config


# ---------------------------------------------------------------------------
# catalogue objects
# ---------------------------------------------------------------------------
@dataclass
class Recording:
    dataset: str          # "chbmit" | "siena"
    patient: str          # patient id used for fold assignment
    case: str             # timeline id (chb01, chb21, PN00_file3 ...)
    path: str
    abs_start: float      # seconds on the case timeline
    duration: float       # seconds
    n_seizures_listed: int = 0

    @property
    def abs_end(self) -> float:
        return self.abs_start + self.duration


@dataclass
class Seizure:
    dataset: str
    patient: str
    case: str
    onset: float          # absolute seconds on the case timeline
    offset: float
    file: str
    leading: bool = True


@dataclass
class Catalog:
    recordings: List[Recording] = field(default_factory=list)
    seizures: List[Seizure] = field(default_factory=list)
    demographics: Dict[str, dict] = field(default_factory=dict)

    def patients(self) -> List[str]:
        return sorted({r.patient for r in self.recordings})

    def recordings_of(self, patient: str) -> List[Recording]:
        return sorted([r for r in self.recordings if r.patient == patient],
                      key=lambda r: (r.case, r.abs_start))

    def seizures_of_case(self, case: str) -> List[Seizure]:
        return sorted([s for s in self.seizures if s.case == case], key=lambda s: s.onset)

    def seizures_of(self, patient: str) -> List[Seizure]:
        return sorted([s for s in self.seizures if s.patient == patient],
                      key=lambda s: (s.case, s.onset))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _clock_to_sec(txt: str) -> Optional[float]:
    """'13:43:04', '24:00:06' or '19.58.36' -> seconds (hours may be >= 24)."""
    if txt is None:
        return None
    m = re.search(r"(\d{1,2})[:.](\d{1,2})[:.](\d{1,2})", txt)
    if not m:
        return None
    h, mi, s = (int(g) for g in m.groups())
    return float(h * 3600 + mi * 60 + s)


def mark_leading(seizures: List[Seizure], leading_gap_min: float) -> None:
    """A seizure is 'leading' if the previous seizure of the same case ended at
    least ``leading_gap_min`` minutes before its onset."""
    by_case: Dict[str, List[Seizure]] = {}
    for s in seizures:
        by_case.setdefault(s.case, []).append(s)
    for lst in by_case.values():
        lst.sort(key=lambda s: s.onset)
        prev_off = None
        for s in lst:
            s.leading = prev_off is None or (s.onset - prev_off) >= leading_gap_min * 60.0
            prev_off = s.offset if prev_off is None else max(prev_off, s.offset)


# ---------------------------------------------------------------------------
# CHB-MIT
# ---------------------------------------------------------------------------
def parse_chbmit_summary(summary_path: str) -> List[dict]:
    """Return one dict per file block: name, start_clock, end_clock, seizures[(on, off)] in s."""
    with open(summary_path, errors="ignore") as f:
        lines = f.read().splitlines()
    blocks: List[dict] = []
    cur = None
    pending_on = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"File Name:\s*(\S+\.edf)", line, re.I)
        if m:
            cur = {"name": m.group(1), "start": None, "end": None, "seizures": []}
            blocks.append(cur)
            pending_on = None
            continue
        if cur is None:
            continue
        if re.match(r"File Start Time", line, re.I):
            cur["start"] = _clock_to_sec(line.split(":", 1)[1])
        elif re.match(r"File End Time", line, re.I):
            cur["end"] = _clock_to_sec(line.split(":", 1)[1])
        elif re.search(r"Seizure.*Start Time", line, re.I):
            m = re.search(r"(\d+)\s*seconds", line)
            pending_on = float(m.group(1)) if m else None
        elif re.search(r"Seizure.*End Time", line, re.I):
            m = re.search(r"(\d+)\s*seconds", line)
            if m and pending_on is not None:
                cur["seizures"].append((pending_on, float(m.group(1))))
            pending_on = None
    return blocks


def _edf_duration(path: str) -> Optional[float]:
    try:
        import mne
        raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
        return float(raw.n_times / raw.info["sfreq"])
    except Exception:
        return None


def build_chbmit_catalog(cfg: Config, duration_fn=_edf_duration) -> Catalog:
    root = cfg.chbmit_root
    case_dirs = sorted(d for d in glob.glob(os.path.join(root, "chb*")) if os.path.isdir(d))
    if not case_dirs:
        raise FileNotFoundError(f"No chbXX folders found under {root}")
    merge = {a: b for a, b in cfg.merge_cases}
    cat = Catalog()
    for cdir in case_dirs:
        case = os.path.basename(cdir.rstrip("/"))
        patient = merge.get(case, case)
        summ = glob.glob(os.path.join(cdir, f"{case}-summary.txt"))
        if not summ:
            continue
        blocks = parse_chbmit_summary(summ[0])
        day = 0
        prev_clock = None
        seq_cursor = 0.0
        for b in blocks:
            path = os.path.join(cdir, b["name"])
            if not os.path.exists(path):
                continue
            dur = None
            if b["start"] is not None and b["end"] is not None:
                dur = (b["end"] - b["start"]) % 86400.0
            hdr = duration_fn(path) if duration_fn else None
            if hdr:
                dur = hdr
            if not dur:
                continue
            if b["start"] is not None:
                clock = b["start"] % 86400.0
                if prev_clock is not None and clock < prev_clock:
                    day += 1
                prev_clock = clock
                abs_start = day * 86400.0 + clock
            else:  # e.g. chb24: no clock times -> place files back to back
                abs_start = seq_cursor
            seq_cursor = abs_start + dur
            cat.recordings.append(Recording("chbmit", patient, case, path, abs_start, dur,
                                            len(b["seizures"])))
            for on, off in b["seizures"]:
                cat.seizures.append(Seizure("chbmit", patient, case, abs_start + on,
                                            abs_start + off, path))
    mark_leading(cat.seizures, cfg.leading_gap_min)
    cat.demographics = parse_chbmit_subject_info(root, merge)
    return cat


def parse_chbmit_subject_info(root: str, merge: Dict[str, str]) -> Dict[str, dict]:
    """SUBJECT-INFO: 'Case  Gender  Age (years)'."""
    out: Dict[str, dict] = {}
    for p in glob.glob(os.path.join(root, "SUBJECT-INFO*")):
        with open(p, errors="ignore") as f:
            for line in f:
                m = re.match(r"\s*(chb\d+)\s+([MF])\s+([\d.]+)", line, re.I)
                if m:
                    case = m.group(1).lower()
                    pid = merge.get(case, case)
                    if pid not in out:  # keep the first record of a merged patient
                        out[pid] = {"sex": m.group(2).upper(), "age": float(m.group(3))}
    return out


# ---------------------------------------------------------------------------
# Siena
# ---------------------------------------------------------------------------
def parse_siena_list(list_path: str) -> List[dict]:
    """Return blocks: file, reg_start, reg_end, seizure (start, end) clock seconds."""
    with open(list_path, errors="ignore") as f:
        lines = f.read().splitlines()
    blocks: List[dict] = []
    cur: Optional[dict] = None
    for raw in lines:
        line = raw.strip()
        low = line.lower()
        if not line:
            continue
        m = re.search(r"file\s*name\s*:?\s*(\S+\.edf)", line, re.I)
        if m:
            cur = {"file": m.group(1), "reg_start": None, "reg_end": None, "sz_start": None, "sz_end": None}
            blocks.append(cur)
            continue
        if cur is None:
            continue
        val = _clock_to_sec(line.split(":", 1)[1] if ":" in line else line)
        if "registration" in low and "start" in low:
            cur["reg_start"] = val
        elif "registration" in low and "end" in low:
            cur["reg_end"] = val
        elif re.search(r"\bstart\s*time", low) or low.startswith("start"):
            cur["sz_start"] = val
        elif re.search(r"\bend\s*time", low) or low.startswith("end"):
            cur["sz_end"] = val
    return blocks


def build_siena_catalog(cfg: Config, duration_fn=_edf_duration) -> Catalog:
    root = cfg.siena_root
    if not root or not os.path.isdir(root):
        raise FileNotFoundError(f"Siena root not found: {root}")
    cat = Catalog()
    pdirs = sorted(d for d in glob.glob(os.path.join(root, "PN*")) if os.path.isdir(d))
    for pdir in pdirs:
        patient = os.path.basename(pdir.rstrip("/"))
        lists = glob.glob(os.path.join(pdir, "Seizures-list-*.txt"))
        blocks = parse_siena_list(lists[0]) if lists else []
        by_file: Dict[str, List[dict]] = {}
        for b in blocks:
            by_file.setdefault(b["file"], []).append(b)
        edfs = sorted(glob.glob(os.path.join(pdir, "*.edf")))
        for i, path in enumerate(edfs):
            fname = os.path.basename(path)
            bl = by_file.get(fname, [])
            dur = duration_fn(path) if duration_fn else None
            if not dur and bl and bl[0]["reg_start"] is not None and bl[0]["reg_end"] is not None:
                dur = (bl[0]["reg_end"] - bl[0]["reg_start"]) % 86400.0
            if not dur:
                continue
            case = f"{patient}_{os.path.splitext(fname)[0]}"
            abs_start = 0.0      # independent timeline per file
            cat.recordings.append(Recording("siena", patient, case, path, abs_start, dur, len(bl)))
            for b in bl:
                if b["reg_start"] is None or b["sz_start"] is None:
                    continue
                on = (b["sz_start"] - b["reg_start"]) % 86400.0
                off = on + max(1.0, ((b["sz_end"] or b["sz_start"]) - b["sz_start"]) % 86400.0)
                cat.seizures.append(Seizure("siena", patient, case, on, off, path))
    mark_leading(cat.seizures, cfg.leading_gap_min)
    return cat


# ---------------------------------------------------------------------------
# reading + preprocessing
# ---------------------------------------------------------------------------
_OLD_NAMES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


def _norm(name: str) -> str:
    n = name.upper().replace("EEG", "").replace(" ", "").replace("-REF", "")
    return n.strip("-_")


def read_edf_bipolar(path: str, channels: List[str], dataset: str) -> Tuple[np.ndarray, float]:
    """Read the requested bipolar channels in microvolts.  Returns (C, N), fs."""
    import mne
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    names = raw.ch_names
    if dataset == "chbmit":
        idx = []
        upper = [n.upper() for n in names]
        for ch in channels:
            cand = [i for i, n in enumerate(upper) if n == ch]
            if not cand:  # duplicates are renamed by MNE, e.g. 'T8-P8-0'
                cand = [i for i, n in enumerate(upper) if n.startswith(ch + "-") and n[len(ch) + 1:].isdigit()]
            if not cand:
                raise KeyError(f"{os.path.basename(path)}: channel {ch} missing")
            idx.append(cand[0])
        data = raw.get_data(picks=idx) * 1e6
        return data.astype(np.float64), fs
    # Siena: referential -> bipolar
    lookup = {_norm(n): i for i, n in enumerate(names)}
    mono = raw.get_data() * 1e6

    def get(el: str) -> np.ndarray:
        for key in (el, _OLD_NAMES.get(el, el)):
            if key in lookup:
                return mono[lookup[key]]
        raise KeyError(f"{os.path.basename(path)}: electrode {el} missing")

    out = []
    for ch in channels:
        a, b = ch.split("-")
        out.append(get(a) - get(b))
    return np.vstack(out).astype(np.float64), fs


def preprocess(x: np.ndarray, fs_in: float, cfg: Config, notch_hz: Optional[float] = None) -> np.ndarray:
    """Zero-phase Butterworth band-pass, notch, polyphase resampling to cfg.fs.

    Normalisation is NOT done here: z-scoring uses training-fold statistics and
    is applied inside the model (buffers), so the cache is fold-independent.
    """
    notch_hz = cfg.notch_hz if notch_hz is None else notch_hz
    sos = signal.butter(cfg.filter_order, cfg.band, btype="bandpass", fs=fs_in, output="sos")
    y = signal.sosfiltfilt(sos, x, axis=-1)
    if notch_hz and notch_hz < fs_in / 2:
        b, a = signal.iirnotch(notch_hz, cfg.notch_q, fs=fs_in)
        y = signal.filtfilt(b, a, y, axis=-1)
    fs_in_i = int(round(fs_in))
    if fs_in_i != cfg.fs:
        g = gcd(cfg.fs, fs_in_i)
        y = signal.resample_poly(y, cfg.fs // g, fs_in_i // g, axis=-1)
    return y.astype(np.float32)


def load_recording(rec: Recording, cfg: Config, reader=read_edf_bipolar) -> np.ndarray:
    x, fs = reader(rec.path, cfg.channels, rec.dataset)
    notch = cfg.notch_hz if rec.dataset == "chbmit" else cfg.notch_hz_siena
    return preprocess(x, fs, cfg, notch)
