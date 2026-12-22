"""Summaries of the pooled grids (E2, E2b, E7, E8, E6): five-run means/SDs per cell, test-selected
best cell per configuration (descriptive), best cell per protocol, rolling-origin per fold, and the
trivial all-bot reference per test set.

Outputs (outputs/main_grid/ unless stated):
  cell_means_concat.csv, best_per_config_concat.csv, best_per_protocol_concat.csv,
  rolling_F13_concat.csv, rolling_best_per_config_concat.csv, allbot_reference.csv
  outputs/meanpool_grid/cell_means_meanpool.csv, best_per_config_meanpool.csv
  outputs/age_ablation/cell_means_age.csv, best_per_config_age.csv
  outputs/baseline_yang2020/summary_pooled.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, best_cells, cell_means, metrics_table  # noqa: E402

COLS = ["accuracy", "macro_f1", "bot_f1", "human_f1", "bot_precision", "bot_recall", "human_precision",
        "human_recall", "balanced_accuracy", "mcc", "auroc", "auprc"]


def main():
    out = C.OUT / "main_grid"
    cm = cell_means(metrics_table("concat"))
    cm.to_csv(out / "cell_means_concat.csv", index=False)
    bc = best_cells(cm)
    bc.to_csv(out / "best_per_config_concat.csv", index=False)
    # best per protocol among the 65 main cells
    rows = []
    for prot in ["random", "chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"]:
        sub = bc[(bc.protocol == prot) & bc.config.isin(C.MAIN_CONFIGS)]
        if sub.empty:
            continue
        top = sub.sort_values("macro_f1", ascending=False).head(3)
        for rank, (_, r) in enumerate(top.iterrows(), 1):
            rows.append({"protocol": prot, "rank": rank, "config": r.config, "clf": r.clf,
                         **{c: r[c] for c in COLS if c in r}, **{c + "_sd": r[c + "_sd"] for c in COLS if c + "_sd" in r}})
    pd.DataFrame(rows).to_csv(out / "best_per_protocol_concat.csv", index=False)
    rol = cm[cm.protocol.str.startswith("rolling") & (cm.config == "F13")]
    rol.to_csv(out / "rolling_F13_concat.csv", index=False)
    bc[bc.protocol.str.startswith("rolling")].to_csv(out / "rolling_best_per_config_concat.csv", index=False)
    # all-bot reference per test set
    ref = []
    for name in ["random_0", "chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"]:
        s = json.load(open(C.CACHE / "splits" / "all" / "_summary.json"))[name]["test"]
        nb, nh = s["bots"], s["humans"]
        bot_f1 = 2 * nb / (2 * nb + nh)
        ref.append({"test_set": name, "n": s["n"], "bots": nb, "humans": nh, "bot_share": nb / s["n"],
                    "allbot_bot_f1": bot_f1, "allbot_macro_f1": bot_f1 / 2, "allbot_accuracy": nb / s["n"]})
    pd.DataFrame(ref).to_csv(out / "allbot_reference.csv", index=False)
    for grid, d in (("meanpool", C.OUT / "meanpool_grid"), ("age", C.OUT / "age_ablation")):
        try:
            m = cell_means(metrics_table(grid))
        except FileNotFoundError:
            continue
        m.to_csv(d / f"cell_means_{grid}.csv", index=False)
        best_cells(m).to_csv(d / f"best_per_config_{grid}.csv", index=False)
    y = cell_means(metrics_table("yang"))
    y.to_csv(C.OUT / "baseline_yang2020" / "summary_pooled.csv", index=False)
    print(bc[bc.protocol.isin(["random", "chrono"])][["protocol", "config", "clf", "macro_f1", "macro_f1_sd",
                                                       "human_recall", "bot_recall", "mean_over_classifiers",
                                                       "n_tied_best"]].round(4).to_string())


if __name__ == "__main__":
    main()
