"""E4: official TwiBot-20 train/dev/test protocol (Table 12), with test-access guard.

Pre-registered rule: outputs/prereg/table12_selection_rule.json. Phases (run in this order):

  fit_dev       fit every candidate cell on the 8,223 tweet-bearing official-train accounts (fixed
                Table 3 hyperparameters, classifier seeds 0-4, no refit on dev, dev never used for
                fitting/scalers/early stopping); predict dev; save models; write dev_metrics.csv.
                Official-test users are neither predicted nor are their labels read.
  freeze        apply the pre-registered selection rule to dev metrics only; write selection.json and
                its SHA-256 (selection.sha256).
  evaluate_test refuses unless selection.json is hash-verified (data_io.selection_frozen); loads
                official-test labels only through data_io.official_test_labels(); predicts test with the
                saved models; writes Table-12 rows (selected cells, bootstrap B=2000) and, separately,
                the supplementary full test grid labelled "not used for any selection".

Candidate cells: primary pool F1-F13 concat x 5 classifiers; mean-pooled F1, F8-F11, F13 x 5;
diagnostics F13noVer, F14, F15, F16 (descriptive only, never selected); Yang-style baseline
(YANG_ref2022, YANG_latestcreated, random forest).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import data_io  # noqa: E402

OUT = C.OUT / "official"
MODELS = OUT / "models"
DEV = OUT / "dev_preds"
TEST = OUT / "test_preds"
RULE = C.PREREG / "table12_selection_rule.json"
PROFILE_ONLY = {"F3", "F4", "F5", "F6", "F7", "F14", "F15"}
CLF_ORDER = {c: i for i, c in enumerate(C.CLASSIFIERS)}
MEANPOOL_CFGS = ["F1", "F8", "F9", "F10", "F11", "F13"]
DIAG_CFGS = ["F13noVer", "F14", "F15", "F16"]


def candidate_cells():
    cells = []
    for cfg in C.MAIN_CONFIGS + DIAG_CFGS:
        for clf in C.CLASSIFIERS:
            cells.append(("concat", cfg, clf))
    for cfg in MEANPOOL_CFGS:
        for clf in C.CLASSIFIERS:
            cells.append(("meanpool", cfg, clf))
    for v in ("ref2022", "latestcreated"):
        cells.append(("profile", f"YANG_{v}", "RF"))
    return cells


def cell_name(rep, cfg, clf):
    return f"{rep}__{cfg}__{clf}"


def official_ids():
    u = pd.read_parquet(C.CACHE / "users.parquet").sort_values("uidx")
    d = {}
    for f in ("train", "dev", "test"):
        s = u[u.source == f]
        d[f] = s[~s.tweetless].ID.tolist()
        d[f + "_tweetless"] = s[s.tweetless].ID.tolist()
    return d


_STORES = {}


def _store(rep):
    from features import FeatureStore
    if rep not in _STORES:
        _STORES[rep] = FeatureStore(text="meanpool" if rep == "meanpool" else C.DEFAULT_TEXT)
    return _STORES[rep]


def _yang_X(variant, train_ids, eval_sets):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "baselines"))
    import yang2020
    feat = yang2020.static_features(variant)
    snl = yang2020.ScreenNameLikelihood().fit(feat.loc[train_ids, "screen_name"].tolist())

    def X(ids):
        m = feat.loc[ids, yang2020.STATIC].to_numpy(dtype=np.float64)
        return np.hstack([m, snl.transform(feat.loc[ids, "screen_name"].tolist())[:, None]])
    return X(train_ids), {k: X(v) for k, v in eval_sets.items()}


def eval_sets_for(cfg, ids, part):
    """Evaluation user lists for a cell on an official partition ('dev' or 'test')."""
    s = {part: ids[part]}
    if cfg in PROFILE_ONLY or cfg.startswith("YANG"):
        s[part + "_tweetless"] = ids[part + "_tweetless"]
    return s


def fit_one(rep, cfg, clf, run, ids, inner):
    from threadpoolctl import threadpool_limits
    import models
    from features import labels
    name = cell_name(rep, cfg, clf)
    mp = MODELS / f"{name}__run{run}.joblib"
    dp = DEV / f"{name}__run{run}.npz"
    if mp.exists() and dp.exists():
        return name
    tr = ids["train"]
    ytr = labels(tr)
    evs = eval_sets_for(cfg, ids, "dev")
    t0 = time.time()
    with threadpool_limits(limits=inner):
        if rep == "profile":
            Xtr, Xev = _yang_X(cfg.split("_", 1)[1], tr, evs)
            sys.path.insert(0, str(Path(__file__).resolve().parent / "baselines"))
            import yang2020
            m = yang2020.make_model(run, n_jobs=inner)
        else:
            fs = _store(rep)
            Xtr = fs.X(cfg, tr)
            Xev = {k: fs.X(cfg, v) for k, v in evs.items()}
            m = models.make(clf, run, n_jobs=inner)
        m.fit(Xtr, ytr)
        out = {}
        for k, X in Xev.items():
            out[f"{k}__pred"] = m.predict(X)
            out[f"{k}__score"] = models.scores(m, X)
            out[f"{k}__ids"] = np.array(evs[k])
    n_seen = int(m.steps[0][1].n_samples_seen_) if clf in C.SCALED and rep != "profile" else -1
    if n_seen >= 0:
        assert n_seen == len(tr)
    MODELS.mkdir(parents=True, exist_ok=True)
    DEV.mkdir(parents=True, exist_ok=True)
    joblib.dump(m, mp.with_suffix(".tmp"))
    os.replace(mp.with_suffix(".tmp"), mp)
    tmp = dp.with_suffix(".tmp.npz")
    np.savez(tmp, n_train=len(tr), n_seen=n_seen, fit_seconds=time.time() - t0, **out)
    os.replace(tmp, dp)
    return name


def dims(rep, cfg):
    if rep == "profile":
        return 20
    return _store("concat").dims(cfg)


def phase_fit_dev(jobs):
    from features import labels
    from metrics import all_metrics
    ids = official_ids()
    assert len(ids["train"]) == 8223 and len(ids["dev"]) == 2350 and len(ids["test"]) == 1173
    cells = [(r, c, k, run) for (r, c, k) in candidate_cells() for run in C.RUNS]
    cells.sort(key=lambda x: (x[2] not in ("RF", "MLP"), x[0] == "profile"))
    inner = max(1, (os.cpu_count() or 16) // jobs)
    t0 = time.time()
    done = 0
    for _ in Parallel(n_jobs=jobs, backend="loky", return_as="generator_unordered")(
            delayed(fit_one)(r, c, k, run, ids, inner) for r, c, k, run in cells):
        done += 1
        if done % 25 == 0 or done == len(cells):
            print(f"{done}/{len(cells)} ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    dim_cache = {}
    for (rep, cfg, clf) in candidate_cells():
        key = (rep, cfg)
        if key not in dim_cache:
            dim_cache[key] = dims(rep, cfg)
        for run in C.RUNS:
            z = np.load(DEV / f"{cell_name(rep, cfg, clf)}__run{run}.npz")
            # dev tweet-bearing (2,350)
            y = labels(list(z["dev__ids"]))
            m = all_metrics(y, z["dev__pred"], z["dev__score"])
            rows.append({"rep": rep, "config": cfg, "clf": clf, "run": run, "dev_set": "dev_2350",
                         "dims": dim_cache[key], **m})
            if "dev_tweetless__pred" in z.files:
                ids_all = list(z["dev__ids"]) + list(z["dev_tweetless__ids"])
                pred_all = np.concatenate([z["dev__pred"], z["dev_tweetless__pred"]])
                sc_all = np.concatenate([z["dev__score"], z["dev_tweetless__score"]])
                m2 = all_metrics(labels(ids_all), pred_all, sc_all)
                rows.append({"rep": rep, "config": cfg, "clf": clf, "run": run, "dev_set": "dev_2365",
                             "dims": dim_cache[key], **m2})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dev_metrics.csv", index=False)
    print("dev metrics rows:", len(df))


def _select(dm, pool_mask, dev_set):
    g = dm[pool_mask & (dm.dev_set == dev_set)].groupby(["rep", "config", "clf"]).agg(
        macro_f1=("macro_f1", "mean"), mcc=("mcc", "mean"), dims=("dims", "first")).reset_index()
    g["cfgnum"] = g.config.map(lambda c: int(c[1:]) if c[1:].isdigit() else 999)
    g["clford"] = g.clf.map(lambda c: CLF_ORDER.get(c, 9))
    g["mf_r"] = g.macro_f1.round(4)
    g["mcc_r"] = g.mcc.round(4)
    # criterion, then tie-break: MCC, fewer dims, classifier order, lower configuration number
    g = g.sort_values(["mf_r", "mcc_r", "dims", "clford", "cfgnum"],
                      ascending=[False, False, True, True, True]).reset_index(drop=True)
    top = g.iloc[0]
    tie = g[g.mf_r == top.mf_r]
    return {"rep": top.rep, "config": top.config, "clf": top.clf,
            "dev_macro_f1_5run_mean": float(top.macro_f1), "dev_mcc_5run_mean": float(top.mcc),
            "dims": int(top.dims), "dev_set": dev_set, "n_pool_cells": int(len(g)),
            "n_tied_on_macro_f1": int(len(tie)),
            "runner_up": {"cell": f"{g.iloc[1].rep}__{g.iloc[1].config}__{g.iloc[1].clf}",
                          "dev_macro_f1": float(g.iloc[1].macro_f1)}}


def phase_freeze():
    if data_io.SELECTION.exists():
        sys.exit("selection.json already exists; refusing to overwrite a frozen selection")
    dm = pd.read_csv(OUT / "dev_metrics.csv")
    main13 = dm.config.isin(C.MAIN_CONFIGS)
    sel = {
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "rule_file": "outputs/prereg/table12_selection_rule.json",
        "rule_sha256": data_io.sha256_file(RULE),
        "selected_on": "official dev only; no official-test prediction or label existed when this file was written",
        "primary": _select(dm, (dm.rep == "concat") & main13, "dev_2350"),
        "context_text_free": _select(dm, (dm.rep == "concat") & dm.config.isin(
            ["F2", "F3", "F4", "F5", "F6", "F7", "F12"]), "dev_2350"),
        "context_text_only": _select(dm, (dm.rep == "concat") & (dm.config == "F1"), "dev_2350"),
        "meanpool": _select(dm, dm.rep == "meanpool", "dev_2350"),
        "baseline": _select(dm, dm.rep == "profile", "dev_2350"),
        "fallback_for_tweetless": _select(dm, (dm.rep == "concat") & dm.config.isin(
            ["F3", "F4", "F5", "F6", "F7"]), "dev_2365"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    data_io.SELECTION.write_text(json.dumps(sel, indent=2), encoding="utf-8")
    h = data_io.sha256_file(data_io.SELECTION)
    data_io.SELECTION_HASH.write_text(f"{h}  selection.json\n", encoding="utf-8")
    print(json.dumps(sel, indent=2))
    print("sha256", h)


def phase_evaluate_test():
    if not data_io.selection_frozen():
        raise data_io.GuardError("evaluate_test refused: selection.json missing or hash mismatch")
    sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
    import boot
    from metrics import all_metrics
    users = pd.read_parquet(C.CACHE / "users.parquet")
    lab = data_io.official_test_labels(users)          # guarded access
    sel = json.loads(data_io.SELECTION.read_text(encoding="utf-8"))
    ids = official_ids()
    TEST.mkdir(parents=True, exist_ok=True)
    # ---- predict test for every saved model (supplementary grid needs all)
    for (rep, cfg, clf) in candidate_cells():
        for run in C.RUNS:
            tp = TEST / f"{cell_name(rep, cfg, clf)}__run{run}.npz"
            if tp.exists():
                continue
            m = joblib.load(MODELS / f"{cell_name(rep, cfg, clf)}__run{run}.joblib")
            evs = eval_sets_for(cfg, ids, "test")
            if rep == "profile":
                _, Xev = _yang_X(cfg.split("_", 1)[1], ids["train"], evs)
            else:
                fs = _store(rep)
                Xev = {k: fs.X(cfg, v) for k, v in evs.items()}
            import models
            out = {}
            for k, X in Xev.items():
                out[f"{k}__pred"] = m.predict(X)
                out[f"{k}__score"] = models.scores(m, X)
                out[f"{k}__ids"] = np.array(evs[k])
            np.savez(tp, **out)

    def preds(rep, cfg, clf, part):
        P, S, I = [], [], None
        for run in C.RUNS:
            z = np.load(TEST / f"{cell_name(rep, cfg, clf)}__run{run}.npz")
            P.append(z[f"{part}__pred"])
            S.append(z[f"{part}__score"])
            I = list(z[f"{part}__ids"])
        return I, P, S

    y1173_ids = ids["test"]
    y1173 = np.array([lab[i] for i in y1173_ids])
    tl_ids = ids["test_tweetless"]
    y1183 = np.concatenate([y1173, np.array([lab[i] for i in tl_ids])])
    W1173, rd1 = boot.weights(y1173, B=C.BOOT_B_TABLE12)
    W1183, rd2 = boot.weights(y1183, B=C.BOOT_B_TABLE12)

    def row(label, users_n, y, P, S, W, cell, extra=None):
        pt = boot.point_runs(y, P)
        bs = boot.boot_runs(y, P, W)
        r = {"row": label, "cell": cell, "n_test": users_n, "n_bots": int(y.sum()),
             "n_humans": int((y == 0).sum())}
        per_run = [all_metrics(y, p, s) for p, s in zip(P, S)]
        for k in ("accuracy", "bot_f1", "macro_f1", "mcc", "human_recall", "balanced_accuracy",
                  "human_f1", "bot_recall"):
            lo, hi = boot.ci(bs[k])
            r[k] = pt[k]
            r[k + "_sd_runs"] = float(np.std([q[k] for q in per_run], ddof=1))
            r[k + "_ci_lo"], r[k + "_ci_hi"] = lo, hi
            r[k + "_ci_halfwidth"] = (hi - lo) / 2
        r["auroc"] = float(np.mean([q["auroc"] for q in per_run]))
        if extra:
            r.update(extra)
        return r

    rows = []
    p = sel["primary"]
    fb = sel["fallback_for_tweetless"]
    I, P, S = preds(p["rep"], p["config"], p["clf"], "test")
    assert I == y1173_ids
    It, Pt, St = preds(fb["rep"], fb["config"], fb["clf"], "test_tweetless")
    assert It == tl_ids
    P83 = [np.concatenate([a, b]) for a, b in zip(P, Pt)]
    S83 = [np.concatenate([a, b]) for a, b in zip(S, St)]
    pc = f"{p['rep']}__{p['config']}__{p['clf']}"
    fc = f"{fb['rep']}__{fb['config']}__{fb['clf']}"
    rows.append(row("headline (dev-selected; 1,183 test accounts; 10 tweetless scored by fallback)",
                    1183, y1183, P83, S83, W1183, f"{pc} + fallback {fc}"))
    rows.append(row("consistency (dev-selected; 1,173 tweet-bearing)", 1173, y1173, P, S, W1173, pc))
    for key, lab_ in (("context_text_free", "best text-free (dev-selected)"),
                      ("context_text_only", "best text-only (dev-selected)"),
                      ("meanpool", "mean-pooled text (dev-selected, secondary)"),
                      ("baseline", "Yang-style profile baseline (re-implemented; dev-selected variant)")):
        c = sel[key]
        I, P, S = preds(c["rep"], c["config"], c["clf"], "test")
        cc = f"{c['rep']}__{c['config']}__{c['clf']}"
        rows.append(row(lab_ + " - 1,173", 1173, y1173, P, S, W1173, cc))
        if key == "baseline":
            It, Pt, St = preds(c["rep"], c["config"], c["clf"], "test_tweetless")
            rows.append(row(lab_ + " - 1,183", 1183, y1183,
                            [np.concatenate([a, b]) for a, b in zip(P, Pt)],
                            [np.concatenate([a, b]) for a, b in zip(S, St)], W1183, cc))
    t12 = pd.DataFrame(rows)
    t12.to_csv(OUT / "table12_rows.csv", index=False)
    # ---- paired delta: headline vs baseline on 1,183 (shared indices), descriptive
    # ---- supplementary full test grid (NOT used for any selection)
    sup = []
    for (rep, cfg, clf) in candidate_cells():
        I, P, S = preds(rep, cfg, clf, "test")
        for run, (pp, ss) in enumerate(zip(P, S)):
            sup.append({"rep": rep, "config": cfg, "clf": clf, "run": run, "n_test": 1173,
                        **all_metrics(y1173, pp, ss)})
    pd.DataFrame(sup).to_csv(OUT / "supplementary_full_test_grid_NOT_USED_FOR_SELECTION.csv", index=False)
    meta = {"selection_sha256": data_io.sha256_file(data_io.SELECTION),
            "bootstrap": {"B": C.BOOT_B_TABLE12, "seed": C.BOOT_SEED, "redrawn_1173": rd1, "redrawn_1183": rd2},
            "evaluated_utc": datetime.now(timezone.utc).isoformat()}
    (OUT / "evaluate_test_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(t12[["row", "cell", "n_test", "accuracy", "bot_f1", "macro_f1", "mcc", "macro_f1_ci_lo",
               "macro_f1_ci_hi"]].round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["fit_dev", "freeze", "evaluate_test"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"fit_dev": lambda: phase_fit_dev(a.jobs), "freeze": phase_freeze,
     "evaluate_test": phase_evaluate_test}[a.phase]()
