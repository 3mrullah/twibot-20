"""Analysis of the BotRGCN-style RGCN runs (design: outputs/gnn/design_frozen.json).

  .env\\python.exe code\\gnn\\analyze.py pooled     -> outputs/gnn/*.csv, decisions_pooled.json
  .env\\python.exe code\\gnn\\analyze.py official   -> outputs/gnn/official/*.csv (official-test labels
                                                      requested ONCE through data_io.official_test_labels;
                                                      every request is appended to
                                                      outputs/gnn/official/test_label_access.log)

Bootstrap: code/analysis/boot.py (seed 20261130, B = 1,000 pooled / 2,000 official, plain user-level
resampling, degenerate resamples redrawn, percentile intervals, five-run mean under one weight matrix).
Random protocol: run r of every model is evaluated on split random_r; the random-side resample b is the
mean over runs of the run-r value under W_r[b] (as code/analysis/transfer_paired.py). All models on one
test set share the weight matrix (paired). Random -> later-block differences combine the two sides as
independent resamples (M2 construction). Subgroup statistics use a weight matrix drawn on the subgroup.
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
import graph as G  # noqa: E402

OUT = C.OUT / "gnn"
OFF = OUT / "official"
GNN = ["RGCN", "NOGRAPH", "RGCN_NOOWN", "DEGNULL_XGB", "DEG_XGB"]
COMP = ["F13_XGB", "F13_XGB_meanpool", "YANG_latestcreated", "YANG_ref2022"]
MODELS = GNN + COMP
PROTS = ["random", "chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"]
M = list(boot.METRICS)
PAIRS = [("RGCN", "F13_XGB"), ("RGCN", "F13_XGB_meanpool"), ("RGCN", "YANG_latestcreated"),
         ("RGCN", "YANG_ref2022"), ("RGCN", "NOGRAPH"), ("RGCN", "RGCN_NOOWN"), ("NOGRAPH", "F13_XGB"),
         ("DEGNULL_XGB", "DEG_XGB"), ("RGCN_NOOWN", "NOGRAPH")]
THR = 0.03


def _npz(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}


def load(model, prot, r):
    split = f"random_{r}" if prot == "random" else prot
    if model in GNN:
        z = _npz(OUT / "preds" / f"{split}__{model}__run{r}.npz")
    elif model == "F13_XGB":
        z = _npz(C.OUT / "main_grid" / "concat" / "preds" / f"{prot}__F13__XGB__run{r}.npz")
    elif model == "F13_XGB_meanpool":
        z = _npz(C.OUT / "meanpool_grid" / "meanpool" / "preds" / f"{prot}__F13__XGB__run{r}.npz")
    else:
        z = _npz(C.OUT / "baseline_yang2020" / "preds" / f"{prot}__{model}__RF__run{r}.npz")
    return z


def split_of(prot, r):
    from splits import load_split
    return load_split("all", f"random_{r}" if prot == "random" else prot)


def side(prot, mask_fn=None, models=MODELS):
    """{model: (point dict, {metric: (B,) array})} on one protocol, optional subgroup mask_fn(prot, r, ids)."""
    res = {m: ({k: 0.0 for k in M}, {k: np.zeros(C.BOOT_B) for k in M}) for m in models}
    n_info = []
    if prot == "random":
        for r in C.RUNS:
            ref = load("RGCN", prot, r)
            ids, y = ref["ids"], ref["y"]
            mask = np.ones(len(ids), bool) if mask_fn is None else mask_fn(prot, r, ids)
            W, _ = boot.weights(y[mask])
            n_info.append((int(mask.sum()), int(y[mask].sum())))
            for m in models:
                z = load(m, prot, r)
                assert (z["ids"] == ids).all(), (m, prot, r)
                p = boot.point_runs(y[mask], [z["pred"][mask]])
                b = boot.boot_runs(y[mask], [z["pred"][mask]], W)
                for k in M:
                    res[m][0][k] += p[k] / len(C.RUNS)
                    res[m][1][k] += b[k] / len(C.RUNS)
        return res, n_info
    ref = load("RGCN", prot, 0)
    ids, y = ref["ids"], ref["y"]
    mask = np.ones(len(ids), bool) if mask_fn is None else mask_fn(prot, 0, ids)
    W, _ = boot.weights(y[mask])
    n_info.append((int(mask.sum()), int(y[mask].sum())))
    for m in models:
        zs = [load(m, prot, r) for r in C.RUNS]
        for z in zs:
            assert (z["ids"] == ids).all(), (m, prot)
        P = [z["pred"][mask] for z in zs]
        res[m] = (boot.point_runs(y[mask], P), boot.boot_runs(y[mask], P, W))
    return res, n_info


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def summary_rows(S, prot, extra=None):
    rows = []
    for m, (pt, bs) in S.items():
        r = {"protocol": prot, "model": m, **(extra or {})}
        for k in M:
            r[k] = pt[k]
            r[k + "_lo"], r[k + "_hi"] = ci(bs[k])
        rows.append(r)
    return rows


def paired_rows(S, prot, extra=None):
    rows = []
    for a, b in PAIRS:
        if a not in S or b not in S:
            continue
        for k in M:
            d = S[a][1][k] - S[b][1][k]
            lo, hi = ci(d)
            rows.append({"protocol": prot, "a": a, "b": b, "metric": k, "a_value": S[a][0][k],
                         "b_value": S[b][0][k], "diff": S[a][0][k] - S[b][0][k], "lo": lo, "hi": hi,
                         "excludes_0": bool(lo > 0 or hi < 0), **(extra or {})})
    return rows


def run_metrics_table():
    from metrics import all_metrics
    rows = []
    for f in sorted((OUT / "preds").glob("*.npz")):
        split, model, run = f.stem.split("__")
        z = _npz(f)
        meta = json.loads(str(z["meta"]))
        rows.append({"split": split, "model": model, "run": int(run[3:]),
                     "diagonal": (not split.startswith("random")) or split == f"random_{run[3:]}",
                     "best_epoch": meta.get("best_epoch"), "epochs_run": meta.get("epochs_run"),
                     "fit_seconds": float(z["fit_seconds"]),
                     **all_metrics(z["y"], z["pred"], z["prob"])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics_runs.csv", index=False)
    return df


def pooled():
    rm = run_metrics_table()
    # seed check (random splits, every seed on every split; descriptive)
    sc = rm[rm.split.str.startswith("random") & rm.model.isin(["RGCN", "NOGRAPH", "RGCN_NOOWN"])]
    sc.groupby(["model", "split"]).macro_f1.agg(["count", "mean", "std", "min", "max"]).reset_index().to_csv(
        OUT / "seedcheck_random.csv", index=False)
    ep = rm[rm.model.isin(["RGCN", "NOGRAPH", "RGCN_NOOWN"])]
    ep.assign(cap_bound=ep.epochs_run >= 200).groupby("model").agg(
        fits=("run", "size"), best_epoch_median=("best_epoch", "median"), best_epoch_min=("best_epoch", "min"),
        best_epoch_max=("best_epoch", "max"), cap_bound_share=("cap_bound", "mean")).reset_index().to_csv(
        OUT / "epochs_summary.csv", index=False)

    sides = {p: side(p)[0] for p in PROTS}
    summ, pair = [], []
    for p in PROTS:
        summ += summary_rows(sides[p], p)
        pair += paired_rows(sides[p], p)
    pd.DataFrame(summ).to_csv(OUT / "summary_pooled.csv", index=False)
    pd.DataFrame(pair).to_csv(OUT / "paired_pooled.csv", index=False)

    # random -> target drops; difference of drops (paired within each side)
    drops = []
    for tgt in PROTS[1:]:
        for m in MODELS:
            for k in ("macro_f1", "human_recall", "bot_recall", "balanced_accuracy", "mcc"):
                d = sides["random"][m][1][k] - sides[tgt][m][1][k]
                lo, hi = ci(d)
                row = {"target": tgt, "model": m, "metric": k, "random": sides["random"][m][0][k],
                       "target_value": sides[tgt][m][0][k],
                       "drop": sides["random"][m][0][k] - sides[tgt][m][0][k], "lo": lo, "hi": hi}
                for ref in ("F13_XGB", "NOGRAPH", "YANG_latestcreated"):
                    if ref == m:
                        continue
                    dr = sides["random"][ref][1][k] - sides[tgt][ref][1][k]
                    dd = d - dr
                    row[f"drop_minus_{ref}"] = row["drop"] - (sides["random"][ref][0][k] - sides[tgt][ref][0][k])
                    row[f"drop_minus_{ref}_lo"], row[f"drop_minus_{ref}_hi"] = ci(dd)
                drops.append(row)
    dr = pd.DataFrame(drops)
    dr.to_csv(OUT / "drops.csv", index=False)

    # rolling: fold 4 - fold 1
    roll = []
    for m in MODELS:
        for k in ("macro_f1", "human_recall", "bot_recall", "balanced_accuracy"):
            row = {"model": m, "metric": k}
            for f in (1, 2, 3, 4):
                row[f"fold{f}"] = sides[f"rolling_{f}"][m][0][k]
            d = sides["rolling_4"][m][1][k] - sides["rolling_1"][m][1][k]
            row["fold4_minus_fold1"] = row["fold4"] - row["fold1"]
            row["lo"], row["hi"] = ci(d)
            roll.append(row)
    pd.DataFrame(roll).to_csv(OUT / "rolling.csv", index=False)

    # subgroups: >= 1 labelled training neighbour vs none; neighbor-null test accounts
    flag_cache = {}

    def has_tr(prot, r, ids):
        key = (prot, r)
        if key not in flag_cache:
            sp = split_of(prot, r)
            assert list(sp["test"]) == list(ids)
            flag_cache[key] = G.train_neighbour_flag(sp["train"], sp["test"])
        return flag_cache[key]
    nul = G.null_map()
    sub_s, sub_p = [], []
    for p in PROTS:
        for name, fn in (("ge1_train_neighbour", lambda pr, r, ids: has_tr(pr, r, ids)),
                         ("no_train_neighbour", lambda pr, r, ids: ~has_tr(pr, r, ids)),
                         ("neighbor_null", lambda pr, r, ids: np.array([nul[i] for i in ids])),
                         ("neighbor_nonnull", lambda pr, r, ids: ~np.array([nul[i] for i in ids]))):
            S, info = side(p, fn)
            ex = {"subgroup": name, "n_test": float(np.mean([a for a, _ in info])),
                  "n_bots": float(np.mean([b for _, b in info]))}
            sub_s += summary_rows(S, p, ex)
            sub_p += paired_rows(S, p, ex)
    pd.DataFrame(sub_s).to_csv(OUT / "subgroup_summary.csv", index=False)
    pd.DataFrame(sub_p).to_csv(OUT / "subgroup_paired.csv", index=False)

    # consistency with round-2 M2 numbers (F13 XGB random -> chrono drop)
    rd = pd.read_csv(C.OUT / "transfer_audit" / "r2_recall_drops.csv")
    ref = rd[(rd.config == "F13") & (rd.clf == "XGB")].iloc[0]
    mine = dr[(dr.target == "chrono") & (dr.model == "F13_XGB") & (dr.metric == "macro_f1")].iloc[0]
    cons = {"F13_XGB_chrono_drop_macro_f1_here": float(mine["drop"]), "in_r2_recall_drops_csv": float(ref.drop_macro_f1),
            "ci_here": [float(mine.lo), float(mine.hi)],
            "ci_r2": [float(ref.drop_macro_f1_lo), float(ref.drop_macro_f1_hi)]}

    # decision rules (frozen design)
    def g(model, tgt, k, col="drop"):
        return dr[(dr.target == tgt) & (dr.model == model) & (dr.metric == k)].iloc[0]
    r_mf, r_hr = g("RGCN", "chrono", "macro_f1"), g("RGCN", "chrono", "human_recall")
    if r_mf.lo > THR and r_hr.lo > 0:
        verdict = "graph reference also degrades chronologically"
    elif r_mf.hi < THR:
        verdict = "graph reference is robust"
    else:
        verdict = "inconclusive"
    rel = ("degrades less than F13 XGB" if r_mf.drop_minus_F13_XGB_hi < 0 else
           "degrades more than F13 XGB" if r_mf.drop_minus_F13_XGB_lo > 0 else "no resolvable difference")
    pp = pd.DataFrame(pair)

    def pr(a, b, p, k="macro_f1"):
        x = pp[(pp.a == a) & (pp.b == b) & (pp.protocol == p) & (pp.metric == k)].iloc[0]
        return {"diff": x["diff"], "lo": x.lo, "hi": x.hi,
                "verdict": "a better" if x.lo > 0 else "a worse" if x.hi < 0 else "no resolvable difference"}
    sm = pd.DataFrame(summ)
    dec = {"design_sha256": hashlib.sha256((OUT / "design_frozen.json").read_bytes()).hexdigest(),
           "P1": {"drop_macro_f1": r_mf["drop"], "ci": [r_mf.lo, r_mf.hi], "drop_human_recall": r_hr["drop"],
                  "ci_human_recall": [r_hr.lo, r_hr.hi], "verdict": verdict},
           "P2": {"drop_minus_F13_XGB": r_mf.drop_minus_F13_XGB,
                  "ci": [r_mf.drop_minus_F13_XGB_lo, r_mf.drop_minus_F13_XGB_hi], "verdict": rel},
           "P3_graph_contribution": {p: pr("RGCN", "NOGRAPH", p) for p in PROTS},
           "P4_rgcn_vs_F13XGB": {p: pr("RGCN", "F13_XGB", p) for p in PROTS},
           "P4_human_recall": {p: pr("RGCN", "F13_XGB", p, "human_recall") for p in PROTS},
           "P5_rgcn_vs_yang_latest": {p: pr("RGCN", "YANG_latestcreated", p) for p in PROTS},
           "P6_degnull": {p: {"macro_f1": float(sm[(sm.protocol == p) & (sm.model == "DEGNULL_XGB")].macro_f1.iloc[0]),
                              "lo": float(sm[(sm.protocol == p) & (sm.model == "DEGNULL_XGB")].macro_f1_lo.iloc[0]),
                              "material": bool(sm[(sm.protocol == p) & (sm.model == "DEGNULL_XGB")].macro_f1_lo.iloc[0] > 0.5)}
                          for p in PROTS},
           "P6_rgcn_minus_noown": {p: pr("RGCN", "RGCN_NOOWN", p) for p in PROTS},
           "consistency": cons}
    (OUT / "decisions_pooled.json").write_text(json.dumps(dec, indent=2, default=float), encoding="utf-8")
    print(json.dumps(dec, indent=1, default=float)[:5000])


# ------------------------------------------------------------------ official (labels touched once)
def official():
    import data_io
    from metrics import all_metrics
    fz = OFF / "official_freeze.json"
    if not fz.exists():
        raise data_io.GuardError("official GNN predictions not frozen")
    frz = json.loads(fz.read_text(encoding="utf-8"))
    for name, h in frz["files"].items():
        assert hashlib.sha256((OFF / "preds" / name).read_bytes()).hexdigest() == h, f"{name} changed after freeze"
    users = pd.read_parquet(C.CACHE / "users.parquet")
    with open(OFF / "test_label_access.log", "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now(timezone.utc).isoformat()} official_test_labels requested by code/gnn/analyze.py official\n")
    lab = data_io.official_test_labels(users)            # the single guarded access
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
            if m in GNN:
                z = _npz(OFF / "preds" / f"{m}__run{r}.npz")
                ids, pred, prob = z["test__ids"], z["test__pred"], z["test__prob"]
                dev_rows.append({"model": m, "run": r, **all_metrics(z["dev__y"], z["dev__pred"], z["dev__prob"])})
            else:
                z = _npz(C.OUT / "official" / "test_preds" / f"{comp_files[m]}__run{r}.npz")
                ids, pred, prob = z["test__ids"], z["test__pred"], z["test__score"]
            assert list(ids) == te, m
            P[m].append(pred)
            runs.append({"model": m, "run": r, **all_metrics(y, pred, prob)})
    pd.DataFrame(runs).to_csv(OFF / "test_metrics_runs.csv", index=False)
    pd.DataFrame(dev_rows).to_csv(OFF / "dev_metrics_runs.csv", index=False)

    def side_off(mask):
        Wm = W if mask.all() else boot.weights(y[mask], B=C.BOOT_B_TABLE12)[0]
        return {m: (boot.point_runs(y[mask], [p[mask] for p in P[m]]),
                    boot.boot_runs(y[mask], [p[mask] for p in P[m]], Wm)) for m in MODELS}
    S = side_off(np.ones(len(te), bool))
    pd.DataFrame(summary_rows(S, "official")).to_csv(OFF / "test_summary.csv", index=False)
    pd.DataFrame(paired_rows(S, "official")).to_csv(OFF / "test_paired.csv", index=False)
    flag = G.train_neighbour_flag(so["train"], te)
    nul = G.null_map()
    nn = np.array([nul[i] for i in te])
    ss, sp_ = [], []
    for name, mask in (("ge1_train_neighbour", flag), ("no_train_neighbour", ~flag),
                       ("neighbor_null", nn), ("neighbor_nonnull", ~nn)):
        Sg = side_off(mask)
        ex = {"subgroup": name, "n_test": int(mask.sum()), "n_bots": int(y[mask].sum())}
        ss += summary_rows(Sg, "official", ex)
        sp_ += paired_rows(Sg, "official", ex)
    pd.DataFrame(ss).to_csv(OFF / "test_subgroup_summary.csv", index=False)
    pd.DataFrame(sp_).to_csv(OFF / "test_subgroup_paired.csv", index=False)
    meta = {"evaluated_utc": datetime.now(timezone.utc).isoformat(), "n_test": len(te), "n_bots": int(y.sum()),
            "bootstrap": {"B": C.BOOT_B_TABLE12, "seed": C.BOOT_SEED, "redrawn": rd},
            "freeze_written_utc": frz["written_utc"], "labels_via": "data_io.official_test_labels"}
    (OFF / "evaluate_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary_rows(S, "official"))[["model", "accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi",
                                                     "human_recall", "bot_recall"]].round(4).to_string())


if __name__ == "__main__":
    {"pooled": pooled, "official": official}[sys.argv[1]]()
