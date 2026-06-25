# MWD Driving Classification — 

```
D:\Projects\2026 - Sensors - Driving Classification\
├── Raw_Data_SubGroup\Raw_Data\        <- 1292 event folders
│   ├── 23_Sub29_0324_2_4pm_8\
│   │   ├── dr_phy_em.csv              (one 60 s window, ~3000 rows @ 20 ms, fully preprocessed)
│   │   └── label.txt                  ({"ur_subur":"U","Q1":4,"Q2":4,"Q3":3,"Q4":3,"Q5":3})
│   └── ...
├── Results\
│   └── mdsi_scores.csv                <- subject,mdsi_safety_score,driver_style  (already built for you)
└── Scripts_v2\                        <- these files
```

## Pipeline

| Script | Role | Output |
|---|---|---|
| `s01_config.py` | paths, params, column map, model grids. | — |
| `s02_feature_extraction.py` | reads every folder, takes last `window_s` of the CSV, builds one feature row | `Results/features_w{5,10,20}s.csv` |
| `s03_classification.py` | 6 classifiers × 7 sensor sets × LOSO; full metrics; RF importance; confusion matrices | `classification_results_w*.csv`, `feature_importance_w*.csv`, `confusion_matrix_*.csv` |
| `s04_visualization.py` | the 3 revision figures | `fig_feature_importance.png`, `fig_window_sensitivity.png`, `fig_confusion_matrices.png` |
| `run_pipeline.py` | one-command driver | — |

## Quick start

```bash
cd "D:\Projects\2026 - Sensors - Driving Classification\Scripts_v2"

# fast smoke test on one window first
python run_pipeline.py --windows 10

# then the full sweep (5, 10, 20 s)
python run_pipeline.py
```

## Packages

```bash
pip install numpy pandas scipy scikit-learn matplotlib heartpy imbalanced-learn
```

`heartpy` (HRV) and `imbalanced-learn` (SMOTE) are optional — missing them just
fills those features with NaN / skips SMOTE, with a printed warning. The pipeline
still runs.

## MDSI file

`Results/mdsi_scores.csv` has 48 subjects, `driver_style` set to the safe/risky split. 
classification for both targets, all 7 sensor sets, metrics, importance, and
confusion-matrix files all produced correctly. Subject↔MDSI matching confirmed
against your real folder names.
