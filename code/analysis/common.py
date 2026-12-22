"""Shared helpers for Stage 5 analyses: loading cached per-cell predictions and summarising grids."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

GRIDS = {"concat": C.OUT / "main_grid" / "concat",
         "meanpool": C.OUT / "meanpool_grid" / "meanpool",
         "age": C.OUT / "age_ablation" / "concat",
         "e10": C.OUT / "selection_regret" / "concat"}


@lru_cache(maxsize=200000)
def load(grid: str, protocol: str, config: str, clf: str, run: int):
    """protocol is the cell-file protocol name ('random' for the random runs)."""
    if grid == "yang":
        p = C.OUT / "baseline_yang2020" / "preds" / f"{protocol}__{config}__{clf}__run{run}.npz"
    else:
        p = GRIDS[grid] / "preds" / f"{protocol}__{config}__{clf}__run{run}.npz"
    z = np.load(p)
    return {k: z[k] for k in ("ids", "y", "pred", "score", "prob")}


def metrics_table(grid: str) -> pd.DataFrame:
    if grid == "yang":
        return pd.read_csv(C.OUT / "baseline_yang2020" / "metrics_pooled.csv")
    return pd.read_csv(GRIDS[grid] / "metrics.csv")


def cell_means(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["protocol", "config", "clf"])
    m = g.mean(numeric_only=True)
    s = g.std(numeric_only=True, ddof=1).add_suffix("_sd")
    return m.join(s).reset_index()


def best_cells(cm: pd.DataFrame) -> pd.DataFrame:
    """Test-selected maximum per (protocol, config) by five-run mean Macro-F1 (descriptive).
    Ties (equal at 4 decimals) are broken by classifier order LR, SVM, RF, XGB, MLP."""
    order = {c: i for i, c in enumerate(C.CLASSIFIERS)}
    cm = cm.copy()
    cm["_r"] = cm.macro_f1.round(4)
    cm["_o"] = cm.clf.map(order)
    cm = cm.sort_values(["protocol", "config", "_r", "_o"], ascending=[True, True, False, True])
    b = cm.groupby(["protocol", "config"]).head(1).drop(columns=["_r", "_o"])
    mo = cm.groupby(["protocol", "config"]).macro_f1.mean().rename("mean_over_classifiers")
    nties = cm.groupby(["protocol", "config"])._r.agg(lambda s: int((s == s.max()).sum())).rename("n_tied_best")
    return b.set_index(["protocol", "config"]).join(mo).join(nties).reset_index()
