"""Evaluation metrics. Bot (label 1) is the positive class throughout."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             roc_auc_score)


def all_metrics(y, pred, score=None, prob=None) -> dict:
    y = np.asarray(y)
    pred = np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    bot_rec = tp / (tp + fn) if tp + fn else 0.0
    hum_rec = tn / (tn + fp) if tn + fp else 0.0
    out = {
        "accuracy": (tp + tn) / len(y),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "bot_f1": f1_score(y, pred, pos_label=1, zero_division=0),
        "human_f1": f1_score(y, pred, pos_label=0, zero_division=0),
        "bot_precision": tp / (tp + fp) if tp + fp else 0.0,
        "bot_recall": bot_rec,
        "human_precision": tn / (tn + fn) if tn + fn else 0.0,
        "human_recall": hum_rec,
        "balanced_accuracy": 0.5 * (bot_rec + hum_rec),
        "mcc": matthews_corrcoef(y, pred),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": len(y),
    }
    if score is not None and len(np.unique(y)) == 2:
        out["auroc"] = roc_auc_score(y, score)
        out["auprc"] = average_precision_score(y, score)
    if prob is not None:
        out["brier"] = float(np.mean((prob - y) ** 2))
        out["ece"] = ece(y, prob)
    return out


def ece(y, prob, n_bins=10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob, bins[1:-1], right=False), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(e)
