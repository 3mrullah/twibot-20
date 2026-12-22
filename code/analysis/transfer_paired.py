"""Round 2, task M2: per-classifier (unselected) random -> later-block overstatement, from EXISTING
per-cell predictions (outputs/main_grid/concat/preds, outputs/meanpool_grid/meanpool/preds). No refits.

Quantity (fixed classifier k, metric m, target protocol t in chrono, rolling_1..4):
  standalone : O = m_random(cfg, k) - m_t(cfg, k)
  gain       : O = [m_random(a, k) - m_random(b, k)] - [m_t(a, k) - m_t(b, k)]
  m_random   = mean over the five random runs (each run has its own 2,350-user test set)
  m_t        = five-run mean on the fixed target test set
Classifier summaries: range (min, max over the five classifiers) and classifier mean (mean of O over
the five classifiers; no selection anywhere).

Bootstrap (exact construction)
  * Pre-registered seed rule (analysis/boot.py): numpy default_rng(20261130), B = 1,000, plain
    user-level resampling with replacement, a resample with one class absent is redrawn.
  * Within one side, every configuration and classifier evaluated on the same test set uses the SAME
    resample matrix, so a gain a - b is a paired (shared-index) difference.
  * Random side: each run r has its own test set and its own matrix W_r; resample b of the random
    side = mean over runs of the run-r value under W_r[b].
  * Target side: one matrix for the fixed test set; resample b = five-run mean under W[b].
  * Across sides the two test sets contain different (partly overlapping) users; resample b of the
    random side and resample b of the target side are combined as O(b) = random(b) - target(b) and
    treated as independent resamples (any covariance from users present in both test sets is
    ignored). Because both sides use the same seed and test-set size, the positional index draws
    coincide but are applied to different user lists; as a check, column ci_shuffled_* pairs random(b)
    with target(pi(b)) for a fixed random permutation pi (seed 7) - if the two intervals agree, the
    alignment does not matter.
  * Interval: percentile 2.5 / 97.5 of O(b). Classifier-mean interval: percentile of the per-resample
    classifier mean (shared W across classifiers within a side).
  * No re-selection of a "best cell" anywhere in this file (contrast with outputs/transfer_audit/
    overstatement.csv rows clf == best_cell, which take the max over classifiers in every resample).

Outputs (new files; round-1 files untouched), outputs/transfer_audit/:
  r2_paired_overstatement.csv        per classifier and classifier-mean/range, Macro-F1 / BAcc /
                                     human recall / bot recall / human F1, concat text, 5 targets
  r2_paired_overstatement_meanpool.csv  same for gains with mean-pooled text (chrono only)
  r2_recall_drops.csv                per classifier random -> chrono drop of human and bot recall,
                                     all 13 configurations
  r2_rolling_fixed_classifier.csv    per classifier, per fold: Human-F1 / Macro-F1 / BAcc / human
                                     recall, and fold-4 minus fold-1 difference with interval
  r2_table14_selection_flags.csv     which Table 14 cells are test-selected and which classifiers
  r2_consistency_check.json          per-classifier Macro-F1 values here vs round-1 overstatement.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boot  # noqa: E402
from common import C, load  # noqa: E402

OUT = C.OUT / "transfer_audit"
CFGS = C.MAIN_CONFIGS
TARGETS = ["chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"]
METRICS = ["macro_f1", "balanced_accuracy", "human_recall", "bot_recall", "human_f1"]
GAINS = {"Metadata over Text (F9-F1)": ("F9", "F1"), "Activity over Text (F10-F1)": ("F10", "F1"),
         "NER over Text (F8-F1)": ("F8", "F1"),
         "Activity over Text+Metadata (F11-F9)": ("F11", "F9"),
         "Metadata over Text+Activity (F11-F10)": ("F11", "F10"),
         "NER over Text+Metadata+Activity (F13-F11)": ("F13", "F11")}
ALONE = {"Text (F1)": "F1", "NER (F2)": "F2", "Metadata (F3)": "F3", "Activity (F4)": "F4",
         "Verification (F5)": "F5", "Metadata w/o verification (F6)": "F6",
         "Metadata+Activity (F7)": "F7", "Full (F13)": "F13"}
PERM = np.random.default_rng(7).permutation(C.BOOT_B)


def side(grid, prot, cfg, clf):
    """(point dict, {metric: (B,) array}) for one cell on one protocol side."""
    if prot == "random":
        pt = {m: 0.0 for m in METRICS}
        bs = {m: np.zeros(C.BOOT_B) for m in METRICS}
        for run in C.RUNS:
            z = load(grid, "random", cfg, clf, run)
            W, _ = boot.weights(z["y"])
            p = boot.point_runs(z["y"], [z["pred"]])
            b = boot.boot_runs(z["y"], [z["pred"]], W)
            for m in METRICS:
                pt[m] += p[m] / len(C.RUNS)
                bs[m] = bs[m] + b[m] / len(C.RUNS)
        return pt, bs
    zs = [load(grid, prot, cfg, clf, r) for r in C.RUNS]
    y = zs[0]["y"]
    for z in zs[1:]:
        assert (z["ids"] == zs[0]["ids"]).all()
    W, _ = boot.weights(y)
    p = boot.point_runs(y, [z["pred"] for z in zs])
    b = boot.boot_runs(y, [z["pred"] for z in zs], W)
    return {m: p[m] for m in METRICS}, {m: b[m] for m in METRICS}


def build(grid, cfgs, targets):
    A = {}
    for cfg in cfgs:
        for clf in C.CLASSIFIERS:
            for prot in ["random"] + targets:
                A[(prot, cfg, clf)] = side(grid, prot, cfg, clf)
    return A


def contrast(A, prot, spec, clf, m, which):
    """value (which=0) or (B,) array (which=1) of a standalone cfg or a gain (a, b)."""
    if isinstance(spec, tuple):
        a, b = spec
        if which == 0:
            return A[(prot, a, clf)][0][m] - A[(prot, b, clf)][0][m]
        return A[(prot, a, clf)][1][m] - A[(prot, b, clf)][1][m]
    return A[(prot, spec, clf)][which][m]


def over_rows(A, specs, targets, grid_name):
    rows = []
    for tgt in targets:
        for name, spec in specs.items():
            kind = "gain" if isinstance(spec, tuple) else "standalone"
            for m in METRICS:
                per_k, per_k_b = {}, {}
                for clf in C.CLASSIFIERS:
                    r0, t0 = contrast(A, "random", spec, clf, m, 0), contrast(A, tgt, spec, clf, m, 0)
                    rb, tb = contrast(A, "random", spec, clf, m, 1), contrast(A, tgt, spec, clf, m, 1)
                    ob, obs = rb - tb, rb - tb[PERM]
                    per_k[clf], per_k_b[clf] = r0 - t0, ob
                    rows.append({"text": grid_name, "target": tgt, "contrast": name, "kind": kind, "metric": m,
                                 "clf": clf, "random_value": r0, "target_value": t0, "overstatement": r0 - t0,
                                 "ci_lo": np.percentile(ob, 2.5), "ci_hi": np.percentile(ob, 97.5),
                                 "ci_shuffled_lo": np.percentile(obs, 2.5),
                                 "ci_shuffled_hi": np.percentile(obs, 97.5),
                                 "ci_excludes_0": bool(np.percentile(ob, 2.5) > 0 or np.percentile(ob, 97.5) < 0)})
                cm = np.mean([per_k_b[k] for k in C.CLASSIFIERS], axis=0)
                vals = np.array(list(per_k.values()))
                rows.append({"text": grid_name, "target": tgt, "contrast": name, "kind": kind, "metric": m,
                             "clf": "classifier_mean",
                             "random_value": np.mean([contrast(A, "random", spec, k, m, 0) for k in C.CLASSIFIERS]),
                             "target_value": np.mean([contrast(A, tgt, spec, k, m, 0) for k in C.CLASSIFIERS]),
                             "overstatement": float(vals.mean()),
                             "ci_lo": np.percentile(cm, 2.5), "ci_hi": np.percentile(cm, 97.5),
                             "ci_excludes_0": bool(np.percentile(cm, 2.5) > 0 or np.percentile(cm, 97.5) < 0),
                             "range_min": float(vals.min()), "range_max": float(vals.max()),
                             "argmin_clf": min(per_k, key=per_k.get), "argmax_clf": max(per_k, key=per_k.get),
                             "n_clf_ci_excludes_0_positive": int(sum(np.percentile(per_k_b[k], 2.5) > 0
                                                                     for k in C.CLASSIFIERS))})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A = build("concat", CFGS, TARGETS)
    specs = {**ALONE, **GAINS}
    ov = pd.DataFrame(over_rows(A, specs, TARGETS, "concat"))
    ov.to_csv(OUT / "r2_paired_overstatement.csv", index=False)

    # consistency with round-1 per-classifier Macro-F1 (same construction for fixed classifiers)
    old = pd.read_csv(OUT / "overstatement.csv")
    mapping = {"Metadata (F9-F1)": "Metadata over Text (F9-F1)", "Activity (F10-F1)": "Activity over Text (F10-F1)",
               "NER (F8-F1)": "NER over Text (F8-F1)", "Metadata alone (F3)": "Metadata (F3)",
               "Activity alone (F4)": "Activity (F4)", "Verification alone (F5)": "Verification (F5)",
               "NER alone (F2)": "NER (F2)", "Metadata w/o verification (F6)": "Metadata w/o verification (F6)",
               "Metadata+Activity (F7)": "Metadata+Activity (F7)", "Text alone (F1)": "Text (F1)"}
    diffs = []
    for _, r in old[old.clf != "best_cell"].iterrows():
        n = ov[(ov.target == r.target) & (ov.clf == r.clf) & (ov.contrast == mapping[r.group]) & (ov.metric == "macro_f1")]
        assert len(n) == 1
        n = n.iloc[0]
        diffs.append(max(abs(n.overstatement - r.overstatement), abs(n.ci_lo - r.lo), abs(n.ci_hi - r.hi)))
    (OUT / "r2_consistency_check.json").write_text(json.dumps(
        {"compared_rows": len(diffs), "max_abs_difference": float(max(diffs)),
         "note": "per-classifier Macro-F1 overstatement and interval vs round-1 overstatement.csv"}, indent=2))

    # mean-pooled text: gains, chrono only (the mean-pooled grid has no rolling cells except F13)
    mp_cfgs = ["F1", "F8", "F9", "F10", "F11", "F13"]
    Amp = build("meanpool", mp_cfgs, ["chrono"])
    mp_specs = {k: v for k, v in GAINS.items() if all(x in mp_cfgs for x in v)}
    mp_specs["Text (F1)"] = "F1"
    mp_specs["Full (F13)"] = "F13"
    pd.DataFrame(over_rows(Amp, mp_specs, ["chrono"], "meanpool")).to_csv(
        OUT / "r2_paired_overstatement_meanpool.csv", index=False)

    # recall drops per classifier, random -> chrono, all 13 configurations
    rd = []
    for cfg in CFGS:
        for clf in C.CLASSIFIERS:
            row = {"config": cfg, "clf": clf}
            for m in ("human_recall", "bot_recall", "balanced_accuracy", "macro_f1"):
                ob = A[("random", cfg, clf)][1][m] - A[("chrono", cfg, clf)][1][m]
                row[f"random_{m}"] = A[("random", cfg, clf)][0][m]
                row[f"chrono_{m}"] = A[("chrono", cfg, clf)][0][m]
                row[f"drop_{m}"] = row[f"random_{m}"] - row[f"chrono_{m}"]
                row[f"drop_{m}_lo"], row[f"drop_{m}_hi"] = np.percentile(ob, [2.5, 97.5])
            hb = (A[("random", cfg, clf)][1]["human_recall"] - A[("chrono", cfg, clf)][1]["human_recall"]) - \
                 (A[("random", cfg, clf)][1]["bot_recall"] - A[("chrono", cfg, clf)][1]["bot_recall"])
            row["human_minus_bot_recall_drop"] = row["drop_human_recall"] - row["drop_bot_recall"]
            row["human_minus_bot_recall_drop_lo"], row["human_minus_bot_recall_drop_hi"] = np.percentile(hb, [2.5, 97.5])
            rd.append(row)
    pd.DataFrame(rd).to_csv(OUT / "r2_recall_drops.csv", index=False)

    # fixed-classifier rolling folds (K-3)
    rf = []
    for cfg in CFGS:
        for clf in C.CLASSIFIERS:
            row = {"config": cfg, "clf": clf}
            for m in ("human_f1", "macro_f1", "balanced_accuracy", "human_recall"):
                for k in (1, 2, 3, 4):
                    row[f"fold{k}_{m}"] = A[(f"rolling_{k}", cfg, clf)][0][m]
                d = A[("rolling_4", cfg, clf)][1][m] - A[("rolling_1", cfg, clf)][1][m]
                row[f"fold4_minus_fold1_{m}"] = row[f"fold4_{m}"] - row[f"fold1_{m}"]
                row[f"fold4_minus_fold1_{m}_lo"], row[f"fold4_minus_fold1_{m}_hi"] = np.percentile(d, [2.5, 97.5])
            rf.append(row)
    pd.DataFrame(rf).to_csv(OUT / "r2_rolling_fixed_classifier.csv", index=False)

    # Table 14 selection flags
    fl = []
    for tgt in TARGETS:
        for name, spec in {**{k: v for k, v in ALONE.items() if k != "Full (F13)"},
                           **{k: v for k, v in GAINS.items() if k in list(GAINS)[:3]}}.items():
            cfgs = spec if isinstance(spec, tuple) else (spec,)
            sel = {}
            for prot in ("random", tgt):
                for c in cfgs:
                    vals = {k: A[(prot, c, k)][0]["macro_f1"] for k in C.CLASSIFIERS}
                    sel[f"{prot if prot == 'random' else 'target'}_{c}"] = max(vals, key=vals.get)
            same = len(set(sel.values())) == 1
            fl.append({"panel": "B", "target": tgt, "row": name, "test_selected": True,
                       "selected_classifiers": json.dumps(sel), "same_classifier_in_all_cells": same,
                       "note": "best cell chosen on each test set separately; interval re-selects the max in every resample"})
        for st in ("Spearman rho, best cells", "Kendall tau, best cells", "Top-3 shared", "Top-5 shared"):
            fl.append({"panel": "A", "target": tgt, "row": st, "test_selected": True,
                       "selected_classifiers": "max over classifiers per configuration on each test set",
                       "same_classifier_in_all_cells": None, "note": ""})
        fl.append({"panel": "A", "target": tgt, "row": "Spearman rho, per-classifier range", "test_selected": False,
                   "selected_classifiers": "none (fixed classifier; range over 5)", "same_classifier_in_all_cells": True,
                   "note": "per-classifier intervals in rank_transfer.csv"})
    pd.DataFrame(fl).to_csv(OUT / "r2_table14_selection_flags.csv", index=False)

    show = ov[(ov.target == "chrono") & (ov.clf == "classifier_mean") & ov.metric.isin(["macro_f1", "balanced_accuracy"])]
    print(show[["contrast", "metric", "overstatement", "ci_lo", "ci_hi", "range_min", "range_max"]].round(4).to_string())
    print(json.loads((OUT / "r2_consistency_check.json").read_text()))


if __name__ == "__main__":
    main()
