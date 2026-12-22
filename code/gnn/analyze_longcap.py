"""Analysis of the longer-training sensitivity run (addendum outputs/gnn_longcap/design_addendum.json).

  .env\\python.exe code\\gnn\\analyze_longcap.py pooled    -> outputs/gnn_longcap/*.csv, rules_longcap.json
  .env\\python.exe code\\gnn\\analyze_longcap.py official  -> outputs/gnn_longcap/official/*.csv (official-test
        labels requested ONCE more through data_io.official_test_labels, after the longer-training official
        predictions were frozen; the access is appended to outputs/gnn_longcap/official/test_label_access.log)

Longer-training models carry the suffix _LC (RGCN_LC, NOGRAPH_LC, RGCN_NOOWN_LC); the 200-epoch models keep
their names. Same bootstrap as code/gnn/analyze.py (boot.py, seed 20261130, B = 1,000 / 2,000), same users,
same weight matrices, so every longer-training minus 200-epoch difference is paired.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "analysis"))
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
import boot  # noqa: E402
import analyze as A  # noqa: E402
import rules as RU  # noqa: E402

LC = C.OUT / "gnn_longcap"
OFF = LC / "official"
CAP = 1000
NETS = ["RGCN", "NOGRAPH", "RGCN_NOOWN"]
LCM = [m + "_LC" for m in NETS]
NAME = {m: m + "_LC" for m in NETS}
_orig_load = A.load


def load(model, prot, r):
    if model.endswith("_LC"):
        split = f"random_{r}" if prot == "random" else prot
        return A._npz(LC / "preds" / f"{split}__{model[:-3]}__run{r}.npz")
    return _orig_load(model, prot, r)


A.load = load
MODELS = NETS + LCM + ["DEGNULL_XGB", "DEG_XGB"] + A.COMP
PAIRS = [("RGCN_LC", "F13_XGB"), ("RGCN_LC", "F13_XGB_meanpool"), ("RGCN_LC", "YANG_latestcreated"),
         ("RGCN_LC", "YANG_ref2022"), ("RGCN_LC", "NOGRAPH_LC"), ("RGCN_LC", "RGCN_NOOWN_LC"),
         ("NOGRAPH_LC", "F13_XGB"), ("NOGRAPH_LC", "F13_XGB_meanpool"),
         ("RGCN_LC", "RGCN"), ("NOGRAPH_LC", "NOGRAPH"), ("RGCN_NOOWN_LC", "RGCN_NOOWN")]
A.PAIRS = PAIRS


def check_addendum():
    h = (LC / "design_addendum_hash.txt").read_text(encoding="utf-8").split()[0]
    assert hashlib.sha256((LC / "design_addendum.json").read_bytes()).hexdigest() == h


def epochs_and_repro():
    rows = []
    for f in sorted((LC / "preds").glob("*.npz")):
        split, model, run = f.stem.split("__")
        z = A._npz(f)
        zo = A._npz(C.OUT / "gnn" / "preds" / f.name)
        m, mo = json.loads(str(z["meta"])), json.loads(str(zo["meta"]))
        rows.append({"protocol_split": split, "model": model, "run": int(run[3:]), "best_epoch": m["best_epoch"],
                     "epochs_run": m["epochs_run"], "cap_bound_1000": m["epochs_run"] >= CAP,
                     "parent_best_epoch": mo["best_epoch"], "parent_epochs_run": mo["epochs_run"],
                     "parent_stopped_by_patience_before_200": mo["epochs_run"] < 200,
                     "parent_patience_exhausted_by_200": (mo["epochs_run"] - 1 - mo["best_epoch"]) >= 30,
                     "identical_predictions": bool((z["pred"] == zo["pred"]).all()),
                     "max_abs_prob_diff": float(np.max(np.abs(z["prob"] - zo["prob"]))),
                     "fit_seconds": float(z["fit_seconds"])})
    for f in sorted((OFF / "preds").glob("*.npz")):
        model, run = f.stem.split("__")
        z = A._npz(f)
        zo = A._npz(C.OUT / "gnn" / "official" / "preds" / f.name)
        m, mo = json.loads(str(z["meta"])), json.loads(str(zo["meta"]))
        rows.append({"protocol_split": "official", "model": model, "run": int(run[3:]), "best_epoch": m["best_epoch"],
                     "epochs_run": m["epochs_run"], "cap_bound_1000": m["epochs_run"] >= CAP,
                     "parent_best_epoch": mo["best_epoch"], "parent_epochs_run": mo["epochs_run"],
                     "parent_stopped_by_patience_before_200": mo["epochs_run"] < 200,
                     "parent_patience_exhausted_by_200": (mo["epochs_run"] - 1 - mo["best_epoch"]) >= 30,
                     "identical_predictions": bool((z["test__pred"] == zo["test__pred"]).all() and (z["dev__pred"] == zo["dev__pred"]).all()),
                     "max_abs_prob_diff": float(max(np.max(np.abs(z["test__prob"] - zo["test__prob"])),
                                                    np.max(np.abs(z["dev__prob"] - zo["dev__prob"])))),
                     "fit_seconds": float(z["fit_seconds"])})
    df = pd.DataFrame(rows)
    df.to_csv(LC / "epochs_runs_longcap.csv", index=False)
    summ = df.groupby("model").agg(fits=("run", "size"), best_epoch_median=("best_epoch", "median"),
                                   best_epoch_min=("best_epoch", "min"), best_epoch_max=("best_epoch", "max"),
                                   epochs_run_max=("epochs_run", "max"), cap_bound_share_1000=("cap_bound_1000", "mean"),
                                   n_cap_bound_1000=("cap_bound_1000", "sum"),
                                   parent_cap_bound_share_200=("parent_stopped_by_patience_before_200", lambda s: 1 - s.mean()),
                                   parent_patience_exhausted_share=("parent_patience_exhausted_by_200", "mean"),
                                   parent_best_epoch_median=("parent_best_epoch", "median")).reset_index()
    summ.to_csv(LC / "epochs_summary_longcap.csv", index=False)
    rep = df[df.parent_patience_exhausted_by_200]
    repro = {"n_fits": int(len(df)), "n_parent_patience_exhausted_by_200": int(len(rep)),
             "n_identical_among_them": int(rep.identical_predictions.sum()),
             "max_abs_prob_diff_among_them": float(rep.max_abs_prob_diff.max()) if len(rep) else None,
             "n_changed_predictions_total": int((~df.identical_predictions).sum()),
             "note": "a fit whose 200-epoch run had exhausted the 30-epoch patience is expected to be identical (deterministic CPU training)"}
    (LC / "reproduction_check.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
    print(summ.round(3).to_string())
    print(repro)
    return df


def pooled():
    check_addendum()
    epochs_and_repro()
    sides = {p: A.side(p, models=MODELS)[0] for p in A.PROTS}
    summ, pair = [], []
    for p in A.PROTS:
        summ += A.summary_rows(sides[p], p)
        pair += A.paired_rows(sides[p], p)
    S, P = pd.DataFrame(summ), pd.DataFrame(pair)
    S.to_csv(LC / "summary_pooled_longcap.csv", index=False)
    P.to_csv(LC / "paired_pooled_longcap.csv", index=False)
    drops = []
    for tgt in A.PROTS[1:]:
        for m in MODELS:
            for k in ("macro_f1", "human_recall", "bot_recall", "balanced_accuracy"):
                d = sides["random"][m][1][k] - sides[tgt][m][1][k]
                lo, hi = A.ci(d)
                row = {"target": tgt, "model": m, "metric": k, "random": sides["random"][m][0][k],
                       "target_value": sides[tgt][m][0][k], "drop": sides["random"][m][0][k] - sides[tgt][m][0][k],
                       "lo": lo, "hi": hi}
                for ref in ("F13_XGB", "F13_XGB_meanpool", "NOGRAPH_LC", "YANG_latestcreated", "YANG_ref2022", m.replace("_LC", "")):
                    if ref == m:
                        continue
                    dr = sides["random"][ref][1][k] - sides[tgt][ref][1][k]
                    key = "PARENT" if ref == m.replace("_LC", "") else ref
                    row[f"drop_minus_{key}"] = row["drop"] - (sides["random"][ref][0][k] - sides[tgt][ref][0][k])
                    row[f"drop_minus_{key}_lo"], row[f"drop_minus_{key}_hi"] = A.ci(d - dr)
                drops.append(row)
    D = pd.DataFrame(drops)
    D.to_csv(LC / "drops_longcap.csv", index=False)
    roll = []
    for m in MODELS:
        for k in ("macro_f1", "human_recall", "bot_recall", "balanced_accuracy"):
            row = {"model": m, "metric": k}
            for f in (1, 2, 3, 4):
                row[f"fold{f}"] = sides[f"rolling_{f}"][m][0][k]
            d = sides["rolling_4"][m][1][k] - sides["rolling_1"][m][1][k]
            row["fold4_minus_fold1"] = row["fold4"] - row["fold1"]
            row["lo"], row["hi"] = A.ci(d)
            if m in LCM or m == "F13_XGB":
                for ref in ("F13_XGB", m.replace("_LC", "")):
                    if ref == m:
                        continue
                    dr = sides["rolling_4"][ref][1][k] - sides["rolling_1"][ref][1][k]
                    key = "PARENT" if ref == m.replace("_LC", "") else ref
                    row[f"trend_minus_{key}"] = row["fold4_minus_fold1"] - (sides["rolling_4"][ref][0][k] - sides["rolling_1"][ref][0][k])
                    row[f"trend_minus_{key}_lo"], row[f"trend_minus_{key}_hi"] = A.ci(d - dr)
            roll.append(row)
    pd.DataFrame(roll).to_csv(LC / "rolling_longcap.csv", index=False)
    print(S[S.model.isin(LCM + NETS)][["protocol", "model", "macro_f1", "human_recall", "balanced_accuracy"]].round(4).to_string())
    print(P[P.metric == "macro_f1"][["protocol", "a", "b", "diff", "lo", "hi"]].round(4).to_string())
    print(D[(D.target == "chrono") & (D.metric == "macro_f1")][["model", "drop", "lo", "hi", "drop_minus_F13_XGB", "drop_minus_F13_XGB_lo",
                                                                  "drop_minus_F13_XGB_hi"]].round(4).to_string())


def official():
    import data_io
    from metrics import all_metrics
    check_addendum()
    fz = OFF / "official_freeze.json"
    if not fz.exists():
        raise data_io.GuardError("longer-training official predictions not frozen")
    frz = json.loads(fz.read_text(encoding="utf-8"))
    for name, h in frz["files"].items():
        assert hashlib.sha256((OFF / "preds" / name).read_bytes()).hexdigest() == h, f"{name} changed after freeze"
    pfz = json.loads((C.OUT / "gnn" / "official" / "official_freeze.json").read_text(encoding="utf-8"))
    for name, h in pfz["files"].items():
        assert hashlib.sha256((C.OUT / "gnn" / "official" / "preds" / name).read_bytes()).hexdigest() == h
    users = pd.read_parquet(C.CACHE / "users.parquet")
    with open(OFF / "test_label_access.log", "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now(timezone.utc).isoformat()} official_test_labels requested by code/gnn/analyze_longcap.py official\n")
    lab = data_io.official_test_labels(users)            # the single further guarded access
    from splits import load_split
    so = load_split("official", "official")
    te = list(so["test"])
    y = np.array([lab[i] for i in te])
    W, rd = boot.weights(y, B=C.BOOT_B_TABLE12)
    comp_files = {"F13_XGB": "concat__F13__XGB", "F13_XGB_meanpool": "meanpool__F13__XGB",
                  "YANG_latestcreated": "profile__YANG_latestcreated__RF", "YANG_ref2022": "profile__YANG_ref2022__RF"}
    P, runs, dev_rows = {}, [], []
    for m in MODELS:
        P[m] = []
        for r in C.RUNS:
            if m in LCM:
                z = A._npz(OFF / "preds" / f"{m[:-3]}__run{r}.npz")
            elif m in A.GNN:
                z = A._npz(C.OUT / "gnn" / "official" / "preds" / f"{m}__run{r}.npz")
            else:
                z = A._npz(C.OUT / "official" / "test_preds" / f"{comp_files[m]}__run{r}.npz")
            if m in A.GNN or m in LCM:
                ids, pred, prob = z["test__ids"], z["test__pred"], z["test__prob"]
                dev_rows.append({"model": m, "run": r, **all_metrics(z["dev__y"], z["dev__pred"], z["dev__prob"])})
            else:
                ids, pred, prob = z["test__ids"], z["test__pred"], z["test__score"]
            assert list(ids) == te, m
            P[m].append(pred)
            runs.append({"model": m, "run": r, **all_metrics(y, pred, prob)})
    pd.DataFrame(runs).to_csv(OFF / "test_metrics_runs_longcap.csv", index=False)
    pd.DataFrame(dev_rows).to_csv(OFF / "dev_metrics_runs_longcap.csv", index=False)
    S = {m: (boot.point_runs(y, P[m]), boot.boot_runs(y, P[m], W)) for m in MODELS}
    pd.DataFrame(A.summary_rows(S, "official")).to_csv(OFF / "test_summary_longcap.csv", index=False)
    pd.DataFrame(A.paired_rows(S, "official")).to_csv(OFF / "test_paired_longcap.csv", index=False)
    meta = {"evaluated_utc": datetime.now(timezone.utc).isoformat(), "n_test": len(te), "n_bots": int(y.sum()),
            "bootstrap": {"B": C.BOOT_B_TABLE12, "seed": C.BOOT_SEED, "redrawn": rd},
            "freeze_written_utc": frz["written_utc"], "labels_via": "data_io.official_test_labels",
            "note": "one further guarded access for the longer-training sensitivity run; no choice is made on these results"}
    (OFF / "evaluate_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(pd.DataFrame(A.summary_rows(S, "official"))[["model", "accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi",
                                                       "human_recall", "bot_recall"]].round(4).to_string())


def rules():
    """Frozen decision rules evaluated with the longer-training networks (control (b) unchanged)."""
    S = pd.read_csv(LC / "summary_pooled_longcap.csv")
    P = pd.read_csv(LC / "paired_pooled_longcap.csv")
    D = pd.read_csv(LC / "drops_longcap.csv")
    OS = pd.read_csv(OFF / "test_summary_longcap.csv")
    OP = pd.read_csv(OFF / "test_paired_longcap.csv")
    res = RU.evaluate(S, P, D, OS, OP, name=NAME, label="longer training, epoch cap 1000 (addendum)")
    ex = RU.extra_drops(models=LCM, refs=("F13_XGB_meanpool", "YANG_ref2022", "YANG_latestcreated"), loader=load,
                        label="longcap")
    ex.to_csv(LC / "extra_drops_longcap.csv", index=False)
    res["extra_drops"] = ex.to_dict(orient="records")
    res["addendum_sha256"] = hashlib.sha256((LC / "design_addendum.json").read_bytes()).hexdigest()
    res["statement_rules"] = {
        "edges_add_no_resolvable_contribution_retained": len(res["rules"]["graph_helps"]["met_on"]) == 0,
        "random_to_chrono_drop_retained": res["rules"]["degrades_robust_inconclusive"]["outcome"] == "graph_reference_also_degrades_chronologically"}
    (C.OUT / "gnn_rules").mkdir(exist_ok=True)
    (C.OUT / "gnn_rules" / "rules_longcap.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    (C.OUT / "gnn_rules" / "rules_longcap_readable.txt").write_text(RU.readable(res), encoding="utf-8")
    print(RU.readable(res))
    print(res["statement_rules"])


if __name__ == "__main__":
    {"pooled": pooled, "official": official, "rules": rules, "epochs": epochs_and_repro}[sys.argv[1]]()
