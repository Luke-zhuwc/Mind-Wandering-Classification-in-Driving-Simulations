"""
s01_config.py  (v3 — Scheme A: per-subject LOSO, 56 result files)
=================================================================
Configuration for the streamlined pipeline that reads the ALREADY-SEGMENTED,
already-preprocessed per-window data:

    Raw_Data_SubGroup/Raw_Data/<event_folder>/
        ├── dr_phy_em.csv   (one 60 s window, ~3000 rows @ 20 ms, fully preprocessed)
        └── label.txt       ({"ur_subur":"U","Q1":4,"Q2":4,"Q3":3,"Q4":3,"Q5":3})

v3 changes (revision round):
  * Classification is leave-one-subject-out, and EVERY subject is reported as a
    separate test fold -> each result file has one row per subject (48 rows).
  * 6 classifiers are written side-by-side as column groups in ONE file per
    (sensor_set, label, window)  ->  7 x 2 x 4 = 56 result files.
  * Expanded GridSearchCV grids (see CLASSIFIER_GRID).
  * Each classifier stores its best grid-search params per fold.
  * RandomForest additionally writes a ranked feature-importance CSV per window.
"""

import os

# ----------------------------------------------------------------------------
# PATHS  (edit to your machine)
# ----------------------------------------------------------------------------
PROJECT_ROOT = r"D:\Projects\2026 - Sensors - Driving Classification"
RAW_DATA_ROOT = os.path.join(PROJECT_ROOT, "Raw_Data_SubGroup", "Raw_Data")  # 1292 event folders
RESULTS_ROOT  = os.path.join(PROJECT_ROOT, "Results")
MDSI_FILE     = os.path.join(RESULTS_ROOT, "mdsi_scores.csv")                 # subject,mdsi_safety_score,driver_style

FEATURES_FILE = os.path.join(RESULTS_ROOT, "features_w{window}s.csv")


# ----------------------------------------------------------------------------
# SAMPLING
# ----------------------------------------------------------------------------
# dr_phy_em.csv is on a uniform 20 ms grid -> 50 Hz effective.
SAMPLE_HZ = 50
SAMPLE_MS = 20

# Each folder holds up to ~60 s. The probe is at the END of the window, so we
# take the LAST `window_s` seconds before probe onset. Sensitivity sweep:
TIME_WINDOWS = [5.0, 10.0, 15.0, 20.0]
PRIMARY_WINDOW = 10.0


# ----------------------------------------------------------------------------
# COLUMN MAP  (names inside dr_phy_em.csv)
# ----------------------------------------------------------------------------
COL = {
    "speed": "Speed", "acc": "Acc", "brake": "Brake", "steering": "Steering",
    "bvp": "BVP", "emg": "EMG", "sc": "SC", "temp": "Temp", "resp": "Resp",
    "eda_tonic": "EDA_Tonic", "eda_phasic": "EDA_Phasic",
    "pupil": "mean_pd",
    "fix_x": "Fixation point X", "fix_y": "Fixation point Y",
    "eye_type": "Eye movement type", "gaze_dur": "Gaze event duration",
    "timestamp": "timestamp",
}


# ----------------------------------------------------------------------------
# LABELS
# ----------------------------------------------------------------------------
def attention_label_from_q1(q1):
    """1,2,3 -> wandering ; 4,5 -> focusing (binary collapse used in the paper)."""
    return "wandering" if int(q1) in (1, 2, 3) else "focusing"

ATTENTION_CLASSES = ["wandering", "focusing"]
DRIVING_STYLE_CLASSES = ["safe", "risky"]


# ----------------------------------------------------------------------------
# FEATURE GROUPS  -> 7 sensor sets
# ----------------------------------------------------------------------------
MODALITY_PREFIXES = {
    "driving": ["speed", "acc", "brake", "steering", "distance"],
    "physio":  ["BVP", "bpm", "ibi", "sdnn", "rmssd", "sdsd", "hr_mad",
                "EMG", "SC", "EDA_Tonic", "EDA_Phasic", "Temp", "Resp"],
    "eye":     ["pupil", "fixation", "gaze"],
}
SENSOR_SETS = {
    "driving_only":   ["driving"],
    "physio_only":    ["physio"],
    "eye_only":       ["eye"],
    "driving_physio": ["driving", "physio"],
    "driving_eye":    ["driving", "eye"],
    "physio_eye":     ["physio", "eye"],
    "all":            ["driving", "physio", "eye"],
}


# ----------------------------------------------------------------------------
# CLASSIFIERS & CV  (revision-round grids)
# ----------------------------------------------------------------------------
# NOTE on choices made during the revision:
#   * LogReg uses solver='liblinear' so BOTH l1 and l2 penalties are valid.
#   * KNN keeps ONLY n_neighbors (leaf_size / algorithm do not change the
#     prediction, only query speed, so they are dropped).
#   * SGD keeps ONLY l2 penalty (per the agreed plan).
#   * AdaBoost uses a DecisionTree base; tune it through estimator__* keys
#     (requires scikit-learn >= 1.2, where the kwarg is `estimator`).
#   * RandomForest grid = the one reported in the paper.
CLASSIFIER_GRID = {
    "LogisticRegression": {
        "C":        [1e-3, 1e-2, 1e-1, 1, 10, 100, 1000],
        "penalty":  ["l1", "l2"],
        "solver":   ["liblinear"],
        "max_iter": [2000],
    },
    "DecisionTree": {
        "criterion": ["gini", "entropy"],
        "max_depth": [4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 30, 40, 50, 70, 90, 120],
    },
    "KNN": {
        "n_neighbors": [10, 13, 16, 19, 22, 25, 28],
    },
    "SGD": {
        "alpha":    [1e-2, 1e-3, 1e-4],
        "penalty":  ["l2"],
        "loss":     ["hinge", "log_loss", "modified_huber", "squared_hinge"],
        "max_iter": [2000],
    },
    "AdaBoost": {
        "estimator__max_depth":         [2, 5, 8, 11],
        "estimator__min_samples_split": [5, 10],
        "n_estimators":                 [10, 50, 100, 250],
        "learning_rate":                [0.01, 0.1],
    },
    "RandomForest": {
        "n_estimators":      [100, 200],
        "max_depth":         [10, 20, 30],
        "min_samples_split": [2, 5],
    },
}
PRIMARY_MODEL_FOR_IMPORTANCE = "RandomForest"
INNER_CV = 3                 # GridSearchCV inner folds (on the 47-subject train set)
RANDOM_STATE = 42
PCA_VARIANCE = 0.90          # set None to disable (only affects classification,
                             # NOT the feature-importance pass)
USE_SMOTE = True


# ----------------------------------------------------------------------------
# OUTPUTS
# ----------------------------------------------------------------------------
# 56 per-subject result files (one row per subject, 48 rows each).
OUT_PERSUBJECT      = "results_{target}_{sensorset}_w{window}s.csv"
# single aggregated files written once at the end of the run:
OUT_POOLED_SUMMARY  = "pooled_summary.csv"
OUT_CONFUSION_SUMMARY = "confusion_summary.csv"
# RF importance, one file per window:
OUT_IMPORTANCE      = "feature_importance_w{window}s.csv"

FIG_IMPORTANCE = "fig_feature_importance.png"
FIG_WINDOW     = "fig_window_sensitivity.png"
FIG_CONFUSION  = "fig_confusion_matrices.png"
FIG_DPI = 300


# ----------------------------------------------------------------------------
# SUBJECT-ID PARSING
# ----------------------------------------------------------------------------
def folder_to_subject(folder_name):
    """Strip the trailing _<eventindex> to recover the subject id."""
    parts = folder_name.split("_")
    if parts and parts[-1].isdigit():
        return "_".join(parts[:-1])
    return folder_name


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def init_dirs():
    ensure_dir(RESULTS_ROOT)


if __name__ == "__main__":
    init_dirs()
    print("v3 config loaded.")
    print("  RAW_DATA_ROOT:", RAW_DATA_ROOT)
    print("  windows:", TIME_WINDOWS, "primary:", PRIMARY_WINDOW)
    print("  sensor sets:", list(SENSOR_SETS))
    print("  classifiers:", list(CLASSIFIER_GRID))
    print("  expected per-subject files: 7 x 2 x 4 =",
          len(SENSOR_SETS) * 2 * len(TIME_WINDOWS))
    print("  example subject parse:", folder_to_subject("23_Sub29_0324_2_4pm_8"))
