"""
s04_visualization.py  (v3)
==========================
Render the publication-quality figures the revision needs, reading the new
Scheme-A outputs written by s03.

Figures (saved to Results/, 300 DPI):
  A. fig_feature_importance.png  -> ranked RF importances        (R1-C8)
       reads feature_importance_w{primary}s.csv
  B. fig_window_sensitivity.png  -> accuracy / F1 vs window size (R1-C4)
       reads pooled_summary.csv
  C. fig_confusion_matrices.png  -> pooled confusion-matrix heatmaps (R1-C7)
       reads confusion_summary.csv

Run after s03:
    python s04_visualization.py
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import s01_config as cfg


# ============================================================================
#  A. FEATURE IMPORTANCE  (RF, original feature space, 'all' sensor set)
# ============================================================================
def plot_feature_importance(window_s=None, top_n=15):
    window_s = window_s or cfg.PRIMARY_WINDOW
    path = os.path.join(cfg.RESULTS_ROOT, cfg.OUT_IMPORTANCE.format(window=int(window_s)))
    if not os.path.exists(path):
        print(f"[s04] importance file missing: {path}")
        return
    df = pd.read_csv(path)
    if df.empty:
        print("[s04] importance file is empty.")
        return

    targets = df["target"].unique()
    fig, axes = plt.subplots(1, len(targets), figsize=(7 * len(targets), 6))
    if len(targets) == 1:
        axes = [axes]

    for ax, target in zip(axes, targets):
        sub = df[(df["target"] == target) & (df["sensor_set"] == "all")]
        sub = sub.sort_values("importance", ascending=False).head(top_n)
        ax.barh(sub["feature"][::-1], sub["importance"][::-1], color="#3b7dd8")
        ax.set_title(f"Top {top_n} features — {target} (w={int(window_s)}s)")
        ax.set_xlabel("Mean RF importance (LOSO)")
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(cfg.RESULTS_ROOT, cfg.FIG_IMPORTANCE)
    plt.savefig(out, dpi=cfg.FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"[s04] saved {out}")


# ============================================================================
#  B. WINDOW-SIZE SENSITIVITY  (pooled metrics, RF, one line per sensor set)
# ============================================================================
def plot_window_sensitivity(metric="accuracy"):
    path = os.path.join(cfg.RESULTS_ROOT, cfg.OUT_POOLED_SUMMARY)
    if not os.path.exists(path):
        print(f"[s04] pooled summary missing: {path}")
        return
    df = pd.read_csv(path)
    df = df[df["classifier"] == cfg.PRIMARY_MODEL_FOR_IMPORTANCE]
    if df.empty:
        print("[s04] no RF rows in pooled summary.")
        return

    targets = df["target"].unique()
    fig, axes = plt.subplots(1, len(targets), figsize=(7 * len(targets), 5), sharey=True)
    if len(targets) == 1:
        axes = [axes]

    for ax, target in zip(axes, targets):
        sub = df[df["target"] == target]
        for set_name in cfg.SENSOR_SETS:
            line = sub[sub["sensor_set"] == set_name].sort_values("window_s")
            if not line.empty:
                ax.plot(line["window_s"], line[metric], marker="o", label=set_name)
        ax.set_title(f"{metric} vs window — {target}")
        ax.set_xlabel("Window size (s)")
        ax.set_ylabel(metric)
        ax.set_xticks(cfg.TIME_WINDOWS)
        ax.grid(alpha=0.3)
    axes[-1].legend(fontsize=8, loc="best")

    plt.tight_layout()
    out = os.path.join(cfg.RESULTS_ROOT, cfg.FIG_WINDOW)
    plt.savefig(out, dpi=cfg.FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"[s04] saved {out}")


# ============================================================================
#  C. CONFUSION MATRICES  (pooled, from confusion_summary.csv)
# ============================================================================
def plot_confusion_matrices(window_s=None):
    window_s = window_s or cfg.PRIMARY_WINDOW
    path = os.path.join(cfg.RESULTS_ROOT, cfg.OUT_CONFUSION_SUMMARY)
    if not os.path.exists(path):
        print(f"[s04] confusion summary missing: {path}")
        return
    df = pd.read_csv(path)
    df = df[(df["window_s"] == window_s) &
            (df["classifier"] == cfg.PRIMARY_MODEL_FOR_IMPORTANCE)]
    if df.empty:
        print("[s04] no confusion rows for the chosen window / RF.")
        return

    # representative sensor set per target
    preferred = {"attention": "physio_eye", "driving_style": "all"}
    chosen = []
    for target, sset in preferred.items():
        r = df[(df["target"] == target) & (df["sensor_set"] == sset)]
        if r.empty:
            r = df[df["target"] == target]
        if not r.empty:
            chosen.append(r.iloc[0])
    if not chosen:
        chosen = [df.iloc[0]]

    fig, axes = plt.subplots(1, len(chosen), figsize=(5 * len(chosen), 4.5))
    if len(chosen) == 1:
        axes = [axes]

    for ax, r in zip(axes, chosen):
        cm = np.array([[r["cm_00"], r["cm_01"]],
                       [r["cm_10"], r["cm_11"]]], dtype=int)
        labels = [r["class_0"], r["class_1"]]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{r['target']} — {r['sensor_set']}")
        vmax = cm.max()
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > vmax / 2 else "black")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out = os.path.join(cfg.RESULTS_ROOT, cfg.FIG_CONFUSION)
    plt.savefig(out, dpi=cfg.FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"[s04] saved {out}")


def run():
    cfg.init_dirs()
    plot_feature_importance()
    plot_window_sensitivity(metric="accuracy")
    plot_window_sensitivity(metric="f1")
    plot_confusion_matrices()


if __name__ == "__main__":
    run()
