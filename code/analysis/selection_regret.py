"""E10: selection regret (pre-registered in claims_criteria.json, E10_selection_regret).

For each base split (chrono; rolling folds 2, 3, 4) and validation scheme
  a = class-stratified random 1/8 of the base training users, b = newest 1/8 by creation date,
the 65 concat cells are fitted on the remaining 7/8 (outputs/selection_regret/concat/) and the cell with
the highest five-run mean validation Macro-F1 is selected (tie-break: Table-12 rule: MCC, fewer dims,
classifier order, lower configuration number). The selected cell refitted on the full base training
set is exactly the corresponding cell of the main grid (same users, same seeds), so its test value is
read from outputs/main_grid/concat. Regret = test-oracle best Macro-F1 among the 65 cells minus the
test Macro-F1 of the selected cell (five-run means).
rolling_3 has the same training set as chrono (checked in e10_splits.py), so it reuses the chrono
validation fits and differs only in its test block.
Additional descriptive row (NOT pre-registered, labelled): scheme 'r' = the cell with the highest
random-protocol test Macro-F1 (the conventional random-split choice), evaluated on the same test set.
Outputs: outputs/selection_regret/selection_regret.csv, validation_metrics.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, cell_means, metrics_table  # noqa: E402

OUT = C.OUT / "selection_regret"
DIMS = {"F1": 768, "F2": 5, "F3": 6, "F4": 2, "F5": 1, "F6": 5, "F7": 8, "F8": 773, "F9": 774,
        "F10": 770, "F11": 776, "F12": 13, "F13": 781}
CLF_ORDER = {c: i for i, c in enumerate(C.CLASSIFIERS)}
BASES = {"chrono": ("e10_chrono", "chrono"), "rolling_2": ("e10_rolling_2", "rolling_2"),
         "rolling_3": ("e10_chrono", "rolling_3"), "rolling_4": ("e10_rolling_4", "rolling_4")}


def select(cm):
    g = cm[cm.config.isin(C.MAIN_CONFIGS)].copy()
    g["mf_r"], g["mcc_r"] = g.macro_f1.round(4), g.mcc.round(4)
    g["dims"] = g.config.map(DIMS)
    g["clford"] = g.clf.map(CLF_ORDER)
    g["cfgnum"] = g.config.str[1:].astype(int)
    g = g.sort_values(["mf_r", "mcc_r", "dims", "clford", "cfgnum"], ascending=[False, False, True, True, True])
    return g.iloc[0], int((g.mf_r == g.iloc[0].mf_r).sum())


def main():
    val = cell_means(metrics_table("e10"))
    val.to_csv(OUT / "validation_metrics.csv", index=False)
    main = cell_means(metrics_table("concat"))
    main = main[main.config.isin(C.MAIN_CONFIGS)]
    rows = []
    rnd = main[main.protocol == "random"]
    for base, (vprefix, test_prot) in BASES.items():
        test = main[main.protocol == test_prot].set_index(["config", "clf"])
        oracle = test.macro_f1.max()
        oracle_cell = test.macro_f1.idxmax()
        for sch in ("a", "b", "r"):
            if sch == "r":
                s, nt = select(rnd)
                vscore = np.nan
            else:
                s, nt = select(val[val.protocol == f"{vprefix}_{sch}"])
                vscore = s.macro_f1
            tv = test.loc[(s.config, s.clf)]
            rows.append({"base": base, "test_protocol": test_prot, "scheme": sch,
                         "scheme_label": {"a": "random 1/8 validation (pre-registered a)",
                                          "b": "newest 1/8 validation (pre-registered b)",
                                          "r": "random-protocol test best (descriptive, not pre-registered)"}[sch],
                         "selected_config": s.config, "selected_clf": s.clf, "validation_macro_f1": vscore,
                         "n_tied_on_validation": nt, "test_macro_f1": tv.macro_f1,
                         "test_human_recall": tv.human_recall, "test_balanced_accuracy": tv.balanced_accuracy,
                         "oracle_config": oracle_cell[0], "oracle_clf": oracle_cell[1], "oracle_macro_f1": oracle,
                         "regret": oracle - tv.macro_f1,
                         "median_test_macro_f1_65": test.macro_f1.median()})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "selection_regret.csv", index=False)
    piv = df.pivot(index="base", columns="scheme", values="regret")
    chrono_benefit = bool(piv.loc["chrono", "b"] < piv.loc["chrono", "a"])
    rolling_benefit = int(sum(piv.loc[f, "b"] < piv.loc[f, "a"] for f in ("rolling_2", "rolling_3", "rolling_4")))
    verdict = {"regret_b_lt_a_chrono": chrono_benefit, "rolling_folds_with_b_lt_a": rolling_benefit,
               "benefit_claimed": chrono_benefit and rolling_benefit >= 2}
    pd.Series(verdict).to_json(OUT / "verdict.json", indent=2)
    print(df[["base", "scheme", "selected_config", "selected_clf", "validation_macro_f1", "test_macro_f1",
              "oracle_macro_f1", "regret"]].round(4).to_string())
    print(verdict)


if __name__ == "__main__":
    main()
