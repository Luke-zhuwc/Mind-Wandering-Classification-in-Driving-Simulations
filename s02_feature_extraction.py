"""
s02_feature_extraction.py  (v2)
===============================
Read every event folder under RAW_DATA_ROOT, take the last `window_s` seconds of
the already-preprocessed dr_phy_em.csv, and summarize into ONE feature row.
The probe answers come from label.txt in the same folder.

Each folder = one probe window. Output = one CSV per time window.

Run:
    python s02_feature_extraction.py
"""

import os
import json

import numpy as np
import pandas as pd
from scipy.stats import iqr, kurtosis, skew

import s01_config as cfg

try:
    import heartpy as hp
    _HAS_HP = True
except ImportError:
    _HAS_HP = False
    print("[s02] heartpy not installed; HRV (bpm/ibi/sdnn/rmssd/sdsd/hr_mad) -> NaN.")


# ----------------------------------------------------------------------------
#  primitives
# ----------------------------------------------------------------------------
def z(sig):
    sig = np.asarray(sig, dtype=float)
    sd = np.nanstd(sig)
    return sig - np.nanmean(sig) if sd == 0 else (sig - np.nanmean(sig)) / sd


def stat_feats(sig, name):
    sig = np.asarray(sig, dtype=float)
    keys = ["mean", "std", "median", "iqr", "max", "min", "range", "kts", "skew"]
    if sig.size == 0 or np.all(np.isnan(sig)):
        return {f"{name}_{k}": np.nan for k in keys}
    return {
        f"{name}_mean":   round(float(np.nanmean(sig)), 4),
        f"{name}_std":    round(float(np.nanstd(sig)), 4),
        f"{name}_median": round(float(np.nanmedian(sig)), 4),
        f"{name}_iqr":    round(float(iqr(sig, nan_policy="omit")), 4),
        f"{name}_max":    round(float(np.nanmax(sig)), 4),
        f"{name}_min":    round(float(np.nanmin(sig)), 4),
        f"{name}_range":  round(float(np.nanmax(sig) - np.nanmin(sig)), 4),
        f"{name}_kts":    round(float(kurtosis(sig, fisher=False, nan_policy="omit")), 4),
        f"{name}_skew":   round(float(skew(sig, nan_policy="omit")), 4),
    }


def hrv_feats(bvp, fs):
    keys = {"bpm": np.nan, "ibi": np.nan, "sdnn": np.nan,
            "rmssd": np.nan, "sdsd": np.nan, "hr_mad": np.nan}
    if not _HAS_HP or len(bvp) < fs:
        return keys
    try:
        _, m = hp.process(np.asarray(bvp, dtype=float), sample_rate=fs)
        for k in keys:
            if k in m:
                # heartpy can return '--' or other non-numeric markers when a
                # metric is undefined; coerce everything to float/NaN.
                val = pd.to_numeric(m[k], errors="coerce")
                keys[k] = float(val) if val is not None and not pd.isna(val) else np.nan
    except Exception:
        pass
    return keys


# ----------------------------------------------------------------------------
#  one folder -> one feature row
# ----------------------------------------------------------------------------
def extract_one(folder_path, window_s):
    csv_path = os.path.join(folder_path, "dr_phy_em.csv")
    lbl_path = os.path.join(folder_path, "label.txt")
    if not (os.path.exists(csv_path) and os.path.exists(lbl_path)):
        return None

    with open(lbl_path) as f:
        label = json.load(f)

    df = pd.read_csv(csv_path)
    n_keep = int(round(window_s * cfg.SAMPLE_HZ))
    if len(df) == 0:
        return None
    seg = df.tail(n_keep) if len(df) > n_keep else df          # last window_s seconds

    folder = os.path.basename(folder_path.rstrip("/\\"))
    row = {
        "subject": cfg.folder_to_subject(folder),
        "event": folder,
        "ur_subur": label.get("ur_subur", "U"),
        "attention_label": cfg.attention_label_from_q1(label["Q1"]),
    }

    def col(key):
        c = cfg.COL[key]
        return pd.to_numeric(seg[c], errors="coerce").values if c in seg.columns else np.array([])

    # ---- physiological (z-normalized per window) ----
    bvp = col("bvp")
    if bvp.size:
        row.update(hrv_feats(bvp, cfg.SAMPLE_HZ))
        row.update(stat_feats(z(bvp), "BVP"))
    row.update(stat_feats(z(col("emg")), "EMG"))
    row.update(stat_feats(z(col("sc")), "SC"))
    row.update(stat_feats(z(col("temp")), "Temp"))
    row.update(stat_feats(z(col("resp")), "Resp"))
    row.update(stat_feats(z(col("eda_tonic")), "EDA_Tonic"))
    row.update(stat_feats(z(col("eda_phasic")), "EDA_Phasic"))

    # ---- eye ----
    pupil = col("pupil")
    row.update(stat_feats(z(pupil), "pupil"))
    fx, fy = col("fix_x"), col("fix_y")
    row["gaze_x_sd"] = round(float(np.nanstd(fx)), 4) if fx.size else np.nan
    row["gaze_y_sd"] = round(float(np.nanstd(fy)), 4) if fy.size else np.nan
    if cfg.COL["eye_type"] in seg.columns and cfg.COL["gaze_dur"] in seg.columns:
        is_fix = seg[cfg.COL["eye_type"]] == "Fixation"
        durs = pd.to_numeric(seg.loc[is_fix, cfg.COL["gaze_dur"]], errors="coerce")
        row["fixation_mean_ms"] = round(float(durs.mean()), 4) if len(durs) else np.nan
        row["fixation_sd_ms"]   = round(float(durs.std()), 4) if len(durs) else np.nan
        row["fixation_count"]   = int(is_fix.sum())

    # ---- driving ----
    row.update(stat_feats(col("speed"), "speed"))
    row.update(stat_feats(col("acc"), "acc"))
    row.update(stat_feats(col("brake"), "brake"))
    row.update(stat_feats(col("steering"), "steering"))
    sp = col("speed")
    row["distance_m"] = round(float(np.nansum(sp) / cfg.SAMPLE_HZ), 4) if sp.size else np.nan

    return row


# ----------------------------------------------------------------------------
#  run all folders for all windows
# ----------------------------------------------------------------------------
def run(windows=None):
    cfg.init_dirs()
    windows = windows or cfg.TIME_WINDOWS
    folders = [e.path for e in os.scandir(cfg.RAW_DATA_ROOT) if e.is_dir()]
    print(f"[s02] found {len(folders)} event folders")

    for w in windows:
        print(f"\n[s02] === window = {w}s ===")
        rows = []
        for i, fp in enumerate(folders):
            r = extract_one(fp, w)
            if r:
                rows.append(r)
            if (i + 1) % 200 == 0:
                print(f"  processed {i+1}/{len(folders)}")
        df = pd.DataFrame(rows)
        out = cfg.FEATURES_FILE.format(window=int(w))
        df.to_csv(out, index=False)
        print(f"[s02] wrote {len(df)} rows x {df.shape[1]} cols -> {out}")


if __name__ == "__main__":
    run()
