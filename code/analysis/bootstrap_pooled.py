"""E13 (and inputs to C5, E7, E8, E9): user-level bootstrap intervals on the pooled protocols.

Design: outputs/prereg/headline_contrasts.json (plain user-level resampling, B=1000, seed 20261130,
one index matrix per test set reused by every configuration -> paired deltas share indices; fixed
test sets: five-run mean per resample; random protocol: per-run intervals, the summary reports the
mean of the five lower and the mean of the five upper bounds, labelled as such).

Outputs (outputs/bootstrap/):
  cell_ci.csv         five-run-mean interval per cell (fixed test sets: chrono, rolling_k) and
                      per-run-interval means (random) for macro_f1, human_recall, balanced_accuracy, bot_f1, accuracy, mcc
  paired_deltas.csv   paired within-classifier deltas A-B (Macro-F1, human recall, balanced accuracy)
  drops.csv           random-minus-chrono (and random-minus-rolling_k) drop per configuration and classifier,
                      with intervals from independent resampling of the random and chronological test sets
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boot  # noqa: E402
from common import C, load  # noqa: E402

BO = C.OUT / "bootstrap"
MET = ("macro_f1", "human_recall", "balanced_accuracy", "bot_f1", "accuracy", "mcc", "bot_recall")
FIXED = ["chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"]

# comparisons: (grid_A, cfg_A, grid_B, cfg_B, label)
COMPARISONS = [
    ("concat", "F8", "concat", "F1", "F8-F1"), ("concat", "F9", "concat", "F1", "F9-F1"),
    ("concat", "F10", "concat", "F1", "F10-F1"), ("concat", "F11", "concat", "F9", "F11-F9"),
    ("concat", "F11", "concat", "F10", "F11-F10"), ("concat", "F13", "concat", "F11", "F13-F11"),
    ("concat", "F3", "concat", "F6", "F3-F6"), ("concat", "F13", "concat", "F13noVer", "F13-F13noVer"),
    ("concat", "F3", "concat", "F5", "F3-F5"),
    ("concat", "F13", "age", "F16", "F13-F16"), ("concat", "F3", "age", "F15", "F3-F15"),
    ("concat", "F5", "age", "F14", "F5-F14"),
    ("meanpool", "F8", "meanpool", "F1", "mp:F8-F1"), ("meanpool", "F9", "meanpool", "F1", "mp:F9-F1"),
    ("meanpool", "F10", "meanpool", "F1", "mp:F10-F1"), ("meanpool", "F11", "meanpool", "F9", "mp:F11-F9"),
    ("meanpool", "F11", "meanpool", "F10", "mp:F11-F10"), ("meanpool", "F13", "meanpool", "F11", "mp:F13-F11"),
    ("meanpool", "F1", "concat", "F1", "F1mp-F1concat"), ("meanpool", "F13", "concat", "F13", "F13mp-F13concat"),
]


def avail(grid, prot, cfg):
    try:
        load(grid, prot, cfg, "LR", 0)
        return True
    except (FileNotFoundError, KeyError):
        return False


def preds(grid, prot, cfg, clf, runs=C.RUNS):
    zs = [load(grid, prot, cfg, clf, r) for r in runs]
    return zs


def boot_metric_fixed(grid, prot, cfg, clf):
    zs = preds(grid, prot, cfg, clf)
    y = zs[0]["y"]
    for z in zs:
        assert (z["ids"] == zs[0]["ids"]).all()
    W, _ = boot.weights(y)
    return boot.boot_runs(y, [z["pred"] for z in zs], W), boot.point_runs(y, [z["pred"] for z in zs]), zs[0]["ids"]


def boot_metric_random_run(grid, cfg, clf, run):
    z = load(grid, "random", cfg, clf, run)
    W, _ = boot.weights(z["y"])
    return boot.boot_runs(z["y"], [z["pred"]], W), boot.point_runs(z["y"], [z["pred"]]), z["ids"]


def cell_cis():
    rows = []
    for grid, cfgs in (("concat", C.MAIN_CONFIGS + ["F13noVer"]), ("meanpool", ["F1", "F8", "F9", "F10", "F11", "F13"]),
                       ("age", ["F14", "F15", "F16"])):
        for cfg in cfgs:
            for clf in C.CLASSIFIERS:
                for prot in FIXED:
                    if not avail(grid, prot, cfg):
                        continue
                    bs, pt, _ = boot_metric_fixed(grid, prot, cfg, clf)
                    r = {"grid": grid, "protocol": prot, "config": cfg, "clf": clf, "interval": "five-run mean"}
                    for k in MET:
                        r[k] = pt[k]
                        r[k + "_lo"], r[k + "_hi"] = boot.ci(bs[k])
                    rows.append(r)
                if avail(grid, "random", cfg):
                    los, his, pts = {k: [] for k in MET}, {k: [] for k in MET}, {k: [] for k in MET}
                    for run in C.RUNS:
                        bs, pt, _ = boot_metric_random_run(grid, cfg, clf, run)
                        for k in MET:
                            lo, hi = boot.ci(bs[k])
                            los[k].append(lo); his[k].append(hi); pts[k].append(pt[k])
                    r = {"grid": grid, "protocol": "random", "config": cfg, "clf": clf,
                         "interval": "mean of five per-run lower/upper bounds"}
                    for k in MET:
                        r[k] = float(np.mean(pts[k]))
                        r[k + "_lo"], r[k + "_hi"] = float(np.mean(los[k])), float(np.mean(his[k]))
                        r[k + "_per_run_lo"] = ";".join(f"{v:.4f}" for v in los[k])
                        r[k + "_per_run_hi"] = ";".join(f"{v:.4f}" for v in his[k])
                    rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(BO / "cell_ci.csv", index=False)
    return df


def paired():
    rows = []
    for ga, ca, gb, cb, lab in COMPARISONS:
        for prot in ["random"] + FIXED:
            if not (avail(ga, prot, ca) and avail(gb, prot, cb)):
                continue
            for clf in C.CLASSIFIERS:
                if prot == "random":
                    los, his, ds = {k: [] for k in MET[:3]}, {k: [] for k in MET[:3]}, {k: [] for k in MET[:3]}
                    for run in C.RUNS:
                        za, zb = load(ga, "random", ca, clf, run), load(gb, "random", cb, clf, run)
                        assert (za["ids"] == zb["ids"]).all()
                        W, _ = boot.weights(za["y"])
                        ba, bb = boot.boot_runs(za["y"], [za["pred"]], W), boot.boot_runs(zb["y"], [zb["pred"]], W)
                        pa, pb = boot.point_runs(za["y"], [za["pred"]]), boot.point_runs(zb["y"], [zb["pred"]])
                        for k in MET[:3]:
                            lo, hi = boot.ci(ba[k] - bb[k])
                            los[k].append(lo); his[k].append(hi); ds[k].append(pa[k] - pb[k])
                    r = {"comparison": lab, "protocol": prot, "clf": clf,
                         "interval": "mean of five per-run lower/upper bounds"}
                    for k in MET[:3]:
                        r[f"delta_{k}"] = float(np.mean(ds[k]))
                        r[f"delta_{k}_lo"], r[f"delta_{k}_hi"] = float(np.mean(los[k])), float(np.mean(his[k]))
                        r[f"delta_{k}_runs_excluding_0"] = int(sum((l > 0) or (h < 0) for l, h in zip(los[k], his[k])))
                    rows.append(r)
                else:
                    za, zb = preds(ga, prot, ca, clf), preds(gb, prot, cb, clf)
                    assert (za[0]["ids"] == zb[0]["ids"]).all()
                    y = za[0]["y"]
                    W, _ = boot.weights(y)
                    ba = boot.boot_runs(y, [z["pred"] for z in za], W)
                    bb = boot.boot_runs(y, [z["pred"] for z in zb], W)
                    pa = boot.point_runs(y, [z["pred"] for z in za])
                    pb = boot.point_runs(y, [z["pred"] for z in zb])
                    r = {"comparison": lab, "protocol": prot, "clf": clf, "interval": "five-run mean, paired"}
                    for k in MET[:3]:
                        r[f"delta_{k}"] = pa[k] - pb[k]
                        r[f"delta_{k}_lo"], r[f"delta_{k}_hi"] = boot.ci(ba[k] - bb[k])
                    rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(BO / "paired_deltas.csv", index=False)
    return df


def drops():
    """Random minus fixed-test-set value per configuration and classifier (independent resampling)."""
    rows = []
    for grid, cfgs in (("concat", C.MAIN_CONFIGS + ["F13noVer"]), ("age", ["F14", "F15", "F16"]),
                       ("meanpool", ["F1", "F8", "F9", "F10", "F11", "F13"])):
        for cfg in cfgs:
            for clf in C.CLASSIFIERS:
                if not avail(grid, "random", cfg):
                    continue
                rb = {k: 0 for k in MET[:3]}
                rp = {k: 0 for k in MET[:3]}
                for run in C.RUNS:
                    bs, pt, _ = boot_metric_random_run(grid, cfg, clf, run)
                    for k in MET[:3]:
                        rb[k] = rb[k] + bs[k] / len(C.RUNS)
                        rp[k] = rp[k] + pt[k] / len(C.RUNS)
                for prot in FIXED:
                    if not avail(grid, prot, cfg):
                        continue
                    bs, pt, _ = boot_metric_fixed(grid, prot, cfg, clf)
                    r = {"grid": grid, "config": cfg, "clf": clf, "vs": prot}
                    for k in MET[:3]:
                        r[f"drop_{k}"] = rp[k] - pt[k]
                        # different users in the two test sets; resamples drawn from different index
                        # matrices are independent draws
                        r[f"drop_{k}_lo"], r[f"drop_{k}_hi"] = boot.ci(rb[k] - bs[k])
                    rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(BO / "drops.csv", index=False)
    return df


if __name__ == "__main__":
    BO.mkdir(parents=True, exist_ok=True)
    parts = sys.argv[1:] or ["cells", "paired", "drops"]
    if "cells" in parts:
        cell_cis()
    if "paired" in parts:
        print(paired().query("protocol=='chrono'")[["comparison", "clf", "delta_macro_f1", "delta_macro_f1_lo",
                                                    "delta_macro_f1_hi"]].round(4).to_string())
    if "drops" in parts:
        drops()
