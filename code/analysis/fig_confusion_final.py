"""Final version (r3): redraw the two confusion-matrix figures of F13 Full with XGBoost from the stored
counts in outputs/audits/confusion_run0_F13XGB.json, with reader-facing titles (no implementation
labels). No model is refitted and no number changes; the cell counts are read from the JSON file
written by code/analysis/e3_audits.py (part_confusion_f13).

Run:  .env\\python.exe code\\analysis\\fig_confusion_final.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def confusion_png(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
    ax.imshow(cm, cmap="Blues")
    labels = ["Human", "Bot"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    src = json.loads((C.OUT / "audits" / "confusion_run0_F13XGB.json").read_text(encoding="utf-8"))
    fig_dir = C.OUT / "figs"
    for prot, fname, name in (("random", "fig3_confusion_random_F13XGB_final.png", "Random split"),
                              ("chrono", "fig4_confusion_temporal_F13XGB_final.png", "Chronological split")):
        d = src[prot]
        cm = np.array([[d["tn"], d["fp"]], [d["fn"], d["tp"]]], dtype=int)
        confusion_png(cm, f"{name}: F13 Full, XGBoost", fig_dir / fname)
        print(prot, cm.tolist(), "->", fig_dir / fname)


if __name__ == "__main__":
    main()
