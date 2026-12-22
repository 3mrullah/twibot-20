"""User-level bootstrap (pre-registered design, outputs/prereg/headline_contrasts.json).

* plain user-level resampling with replacement (natural prevalence, not stratified)
* numpy.random.default_rng(20261130); one index matrix (B, n_test) per test set, reused by every
  configuration evaluated on that test set, so paired deltas share resample indices
* a resample in which one class is absent is redrawn (counted)
* five-run mean: each resample evaluates every run's predictions on the same resampled users and
  averages over runs (covers test-user sampling only, not training variance)
* percentile 95% intervals (2.5th, 97.5th)
Resamples are represented as count-weight matrices W (B, n): W[b, i] = times user i is drawn.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

METRICS = ("accuracy", "macro_f1", "bot_f1", "human_f1", "mcc", "human_recall", "bot_recall",
           "balanced_accuracy")


@lru_cache(maxsize=64)
def _weights_cached(n: int, B: int, seed: int, ykey: bytes):
    y = np.frombuffer(ykey, dtype=np.int8)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    redrawn = 0
    while True:
        W = np.zeros((B, n), dtype=np.int32)
        rows = np.repeat(np.arange(B), n)
        np.add.at(W, (rows, idx.ravel()), 1)
        nb = W @ y.astype(np.int64)
        bad = np.where((nb == 0) | (nb == n))[0]
        if len(bad) == 0:
            break
        redrawn += len(bad)
        idx[bad] = rng.integers(0, n, size=(len(bad), n))
    return W, redrawn


def weights(y, B=C.BOOT_B, seed=C.BOOT_SEED):
    """Weight matrix for a test set with labels y (order = the test set's user order)."""
    y = np.asarray(y).astype(np.int8)
    return _weights_cached(len(y), B, seed, y.tobytes())


def metrics_from_counts(tp, fp, fn, tn):
    tp, fp, fn, tn = (np.asarray(a, dtype=np.float64) for a in (tp, fp, fn, tn))
    n = tp + fp + fn + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        bot_f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        hum_f1 = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
        bot_rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        hum_rec = np.where(tn + fp > 0, tn / (tn + fp), 0.0)
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0)
    return {"accuracy": (tp + tn) / n, "macro_f1": 0.5 * (bot_f1 + hum_f1), "bot_f1": bot_f1,
            "human_f1": hum_f1, "mcc": mcc, "human_recall": hum_rec, "bot_recall": bot_rec,
            "balanced_accuracy": 0.5 * (bot_rec + hum_rec)}


def boot_runs(y, preds, W):
    """preds: list of prediction vectors (one per run) aligned with y. Returns {metric: (B,) run-mean}."""
    y = np.asarray(y)
    acc = None
    for p in preds:
        p = np.asarray(p)
        tp = W @ ((p == 1) & (y == 1)).astype(np.int64)
        fp = W @ ((p == 1) & (y == 0)).astype(np.int64)
        fn = W @ ((p == 0) & (y == 1)).astype(np.int64)
        tn = W @ ((p == 0) & (y == 0)).astype(np.int64)
        m = metrics_from_counts(tp, fp, fn, tn)
        acc = m if acc is None else {k: acc[k] + m[k] for k in m}
    return {k: v / len(preds) for k, v in acc.items()}


def point_runs(y, preds):
    y = np.asarray(y)
    out = None
    for p in preds:
        p = np.asarray(p)
        m = metrics_from_counts(((p == 1) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum(),
                                ((p == 0) & (y == 1)).sum(), ((p == 0) & (y == 0)).sum())
        out = m if out is None else {k: out[k] + m[k] for k in m}
    return {k: float(v / len(preds)) for k, v in out.items()}


def ci(a):
    a = np.asarray(a)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
