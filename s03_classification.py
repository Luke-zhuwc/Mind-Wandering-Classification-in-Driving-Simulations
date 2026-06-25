"""
s03_classification.py  (v3 — Scheme A)
======================================
Leave-one-subject-out classification answering the Sensors reviewer comments.

For each (sensor_set, label, window):
  * 48 subjects, each used once as the LOSO test fold  -> 48 rows per file
  * 6 classifiers written SIDE-BY-SIDE as column groups:
        <clf>_accuracy, <clf>_balanced_accuracy, <clf>_precision,
        <clf>_recall, <clf>_f1, <clf>_best_params
  * GridSearchCV (inner cv) selects hyper-params INSIDE each train fold, so the
    best params are reported per subject (R1-C6).
  * metrics beyond accuracy + confusion matrices (R1-C7).
  * RandomForest feature-importance ranking (R1-C8).
  * swept across all time windows (R1-C4).

File layout written to Results/:
  results_{target}_{sensorset}_w{window}s.xlsx   x 56   (48 rows each)
  pooled_summary.csv          -> pooled (48-fold) metrics, all combos x 6 clf
  confusion_summary.csv       -> pooled 2x2 confusion matrix, all combos x 6 clf
  feature_importance_w{w}s.csv-> ranked RF importances (no PCA), per window

IMPORTANT on driving_style:
  driving_style is a SUBJECT-LEVEL label, so a LOSO test subject contains only
  ONE class. Per-subject balanced_accuracy / precision / recall / f1 are
  therefore degenerate for that target; only per-subject ACCURACY and the
  POOLED metrics in pooled_summary.csv are meaningful. Read those for the paper.

Run:
    python s03_classification.py
"""

import os
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, confusion_matrix)

import s01_config as cfg

warnings.filterwarnings("ignore")

try:
    from imblearn.over_sampling import SMOTE
    _HAS_SMOTE = True
except ImportError:
    _HAS_SMOTE = False
    print("[s03] imbalanced-learn not installed; SMOTE disabled.")


# ----------------------------------------------------------------------------
#  classifier factory
# ----------------------------------------------------------------------------
def make_clf(name):
    rs = cfg.RANDOM_STATE
    if name == "AdaBoost":
        base = DecisionTreeClassifier(random_state=rs)
        try:                                    # sklearn >= 1.2
            return AdaBoostClassifier(estimator=base, random_state=rs)
        except TypeError:                       # very old sklearn fallback
            return AdaBoostClassifier(base_estimator=base, random_state=rs)
    return {
        "LogisticRegression": LogisticRegression(random_state=rs),
        "DecisionTree":       DecisionTreeClassifier(random_state=rs),
        "KNN":                KNeighborsClassifier(),
        "SGD":                SGDClassifier(random_state=rs),
        "RandomForest":       RandomForestClassifier(random_state=rs),
    }[name]


# ----------------------------------------------------------------------------
#  column / label helpers
# ----------------------------------------------------------------------------
def select_columns(df, modalities):
    prefixes = []
    for m in modalities:
        prefixes += cfg.MODALITY_PREFIXES[m]
    skip = {"subject", "event", "ur_subur", "attention_label", "driving_style"}
    cols = []
    for c in df.columns:
        if c in skip:
            continue
        if any(c.lower().startswith(p.lower()) for p in prefixes):
            cols.append(c)
    return cols


def attach_driving_style(df):
    if not os.path.exists(cfg.MDSI_FILE):
        print(f"[s03] MDSI file missing ({cfg.MDSI_FILE}); driving-style skipped.")
        return None
    mdsi = pd.read_csv(cfg.MDSI_FILE)
    if "driver_style" not in mdsi.columns:
        mean = mdsi["mdsi_safety_score"].mean()
        mdsi["driver_style"] = np.where(mdsi["mdsi_safety_score"] >= mean, "risky", "safe")
    mdsi["driver_style"] = mdsi["driver_style"].astype(str).str.strip().str.lower()
    merged = df.merge(mdsi[["subject", "driver_style"]], on="subject", how="left")
    merged = merged.rename(columns={"driver_style": "driving_style"})
    n_match = merged["driving_style"].notna().sum()
    print(f"[s03] matched driving style for {n_match}/{len(merged)} rows "
          f"({merged['subject'].nunique()} subjects).")
    return merged


# ----------------------------------------------------------------------------
#  metrics
# ----------------------------------------------------------------------------
def metric_dict(yt, yp):
    return {
        "accuracy":          round(accuracy_score(yt, yp), 4),
        "balanced_accuracy": round(balanced_accuracy_score(yt, yp), 4),
        "precision":         round(precision_score(yt, yp, average="macro", zero_division=0), 4),
        "recall":            round(recall_score(yt, yp, average="macro", zero_division=0), 4),
        "f1":                round(f1_score(yt, yp, average="macro", zero_division=0), 4),
    }


def maybe_smote(X, y):
    if not (cfg.USE_SMOTE and _HAS_SMOTE) or len(np.unique(y)) < 2:
        return X, y
    nmin = int(np.min(np.bincount(pd.factorize(y)[0])))
    if nmin <= 1:
        return X, y
    try:
        return SMOTE(random_state=cfg.RANDOM_STATE,
                     k_neighbors=min(5, nmin - 1)).fit_resample(X, y)
    except Exception:
        return X, y


# ----------------------------------------------------------------------------
#  LOSO over ALL classifiers for one (target, sensor_set, window)
#  -> returns (per_subject_df [48 rows], pooled_rows, confusion_rows)
# ----------------------------------------------------------------------------
def loso_allclf(wdf, cols, label_col, classes, subjects, window_s, tname, sset):
    X = wdf[cols].values
    y = wdf[label_col].astype(str).values
    g = wdf["subject"].values
    clf_names = list(cfg.CLASSIFIER_GRID)

    per_rows = []
    pool_yt = {c: [] for c in clf_names}
    pool_yp = {c: [] for c in clf_names}
    bp_hist = {c: [] for c in clf_names}

    for s in subjects:
        tr = g != s
        te = g == s
        if te.sum() == 0:
            continue
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]

        # ---- preprocessing fit on TRAIN ONLY (shared across classifiers) ----
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr)
        Xte_s = sc.transform(Xte)
        if cfg.PCA_VARIANCE:
            pca = PCA(n_components=cfg.PCA_VARIANCE, random_state=cfg.RANDOM_STATE)
            Xtr_p = pca.fit_transform(Xtr_s)
            Xte_p = pca.transform(Xte_s)
        else:
            Xtr_p, Xte_p = Xtr_s, Xte_s
        Xtr_r, ytr_r = maybe_smote(Xtr_p, ytr)

        row = {"subject": s, "n_test": int(te.sum()),
               "n_classes_test": int(len(np.unique(yte)))}

        for clf in clf_names:
            try:
                gs = GridSearchCV(make_clf(clf), cfg.CLASSIFIER_GRID[clf],
                                  cv=cfg.INNER_CV, scoring="accuracy", n_jobs=-1)
                gs.fit(Xtr_r, ytr_r)
                model, bp = gs.best_estimator_, gs.best_params_
            except Exception as e:
                model, bp = make_clf(clf).fit(Xtr_r, ytr_r), {"_error": str(e)[:60]}
            yp = model.predict(Xte_p)

            for k, v in metric_dict(yte, yp).items():
                row[f"{clf}_{k}"] = v
            row[f"{clf}_best_params"] = str(bp)

            pool_yt[clf].extend(yte.tolist())
            pool_yp[clf].extend(yp.tolist())
            bp_hist[clf].append(str(bp))

        per_rows.append(row)

    # ---- pooled (48-fold) metrics, modal params, confusion matrix ----
    pooled_rows, conf_rows = [], []
    for clf in clf_names:
        if not pool_yt[clf]:
            continue
        pm = metric_dict(pool_yt[clf], pool_yp[clf])
        modal = Counter(bp_hist[clf]).most_common(1)[0][0] if bp_hist[clf] else ""
        pooled_rows.append({"window_s": window_s, "target": tname, "sensor_set": sset,
                            "classifier": clf, **pm, "modal_best_params": modal})

        cm = confusion_matrix(pool_yt[clf], pool_yp[clf], labels=classes)
        crow = {"window_s": window_s, "target": tname, "sensor_set": sset,
                "classifier": clf, "class_0": classes[0], "class_1": classes[1]}
        # binary 2x2: rows=true, cols=pred, in `classes` order
        crow["cm_00"], crow["cm_01"] = int(cm[0, 0]), int(cm[0, 1])
        crow["cm_10"], crow["cm_11"] = int(cm[1, 0]), int(cm[1, 1])
        conf_rows.append(crow)

    return pd.DataFrame(per_rows), pooled_rows, conf_rows


# ----------------------------------------------------------------------------
#  RandomForest feature importance (no PCA -> original feature space)  R1-C8
# ----------------------------------------------------------------------------
def rf_importance(X, y, groups, names):
    subjects = np.unique(groups)
    acc = np.zeros(len(names))
    n = 0
    for s in subjects:
        tr = groups != s
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        ytr = y[tr]
        Xtr, ytr = maybe_smote(Xtr, ytr)
        rf = RandomForestClassifier(n_estimators=200,
                                    random_state=cfg.RANDOM_STATE).fit(Xtr, ytr)
        acc += rf.feature_importances_
        n += 1
    return acc / max(n, 1)


# ----------------------------------------------------------------------------
#  file writer (csv)
# ----------------------------------------------------------------------------
def write_table(df, path):
    df.to_csv(path, index=False)
    return path


# ----------------------------------------------------------------------------
#  one window
# ----------------------------------------------------------------------------
def run_window(window_s):
    fpath = cfg.FEATURES_FILE.format(window=int(window_s))
    if not os.path.exists(fpath):
        print(f"[s03] features missing for {window_s}s ({fpath}); skip.")
        return [], []
    df = pd.read_csv(fpath)

    # Coerce feature columns to numeric (heartpy may emit '--' for undefined HRV).
    non_feat = {"subject", "event", "ur_subur", "attention_label", "driving_style"}
    for c in df.columns:
        if c not in non_feat:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(axis=1, how="all")
    df = df.fillna(df.median(numeric_only=True))
    df = df.fillna(0)

    df_style = attach_driving_style(df)
    targets = {"attention": ("attention_label", cfg.ATTENTION_CLASSES, df)}
    if df_style is not None:
        targets["driving_style"] = ("driving_style", cfg.DRIVING_STYLE_CLASSES, df_style)

    pooled_all, conf_all, imp_rows = [], [], []

    for tname, (label_col, classes, wdf) in targets.items():
        wdf = wdf.dropna(subset=[label_col])
        if wdf[label_col].nunique() < 2:
            print(f"[s03] {tname}: <2 classes, skipped.")
            continue
        subjects = sorted(wdf["subject"].unique())

        for sset, mods in cfg.SENSOR_SETS.items():
            cols = select_columns(wdf, mods)
            if not cols:
                print(f"[s03] {tname}/{sset}: no feature columns, skipped.")
                continue

            per_df, pooled, conf = loso_allclf(
                wdf, cols, label_col, classes, subjects, window_s, tname, sset)

            base = os.path.join(cfg.RESULTS_ROOT, cfg.OUT_PERSUBJECT.format(
                target=tname, sensorset=sset, window=int(window_s)))
            out = write_table(per_df, base)
            print(f"[s03] {tname}/{sset}: {len(per_df)} subject rows -> "
                  f"{os.path.basename(out)}")

            pooled_all += pooled
            conf_all += conf

            # RF importance (separate pass, original feature space)
            imp = rf_importance(wdf[cols].values, wdf[label_col].astype(str).values,
                                wdf["subject"].values, cols)
            order = np.argsort(imp)[::-1]
            for rank, idx in enumerate(order, 1):
                imp_rows.append({"window_s": window_s, "target": tname,
                                 "sensor_set": sset, "rank": rank,
                                 "feature": cols[idx],
                                 "importance": round(float(imp[idx]), 6)})

    # per-window importance file
    pd.DataFrame(imp_rows).to_csv(
        os.path.join(cfg.RESULTS_ROOT, cfg.OUT_IMPORTANCE.format(window=int(window_s))),
        index=False)
    print(f"[s03] window {window_s}s done.")
    return pooled_all, conf_all


# ----------------------------------------------------------------------------
#  driver
# ----------------------------------------------------------------------------
def run(windows=None):
    cfg.init_dirs()
    pooled_all, conf_all = [], []
    for w in (windows or cfg.TIME_WINDOWS):
        print(f"\n[s03] ===== classification: window = {w}s =====")
        p, c = run_window(w)
        pooled_all += p
        conf_all += c

    if pooled_all:
        pd.DataFrame(pooled_all).to_csv(
            os.path.join(cfg.RESULTS_ROOT, cfg.OUT_POOLED_SUMMARY), index=False)
        print(f"[s03] wrote {cfg.OUT_POOLED_SUMMARY} ({len(pooled_all)} rows).")
    if conf_all:
        pd.DataFrame(conf_all).to_csv(
            os.path.join(cfg.RESULTS_ROOT, cfg.OUT_CONFUSION_SUMMARY), index=False)
        print(f"[s03] wrote {cfg.OUT_CONFUSION_SUMMARY} ({len(conf_all)} rows).")


if __name__ == "__main__":
    run()
