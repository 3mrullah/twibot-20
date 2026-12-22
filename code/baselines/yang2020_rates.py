"""Round 2, task M1(b): rate-only variants of the Yang-style profile baseline.

The round-1 baseline (code/baselines/yang2020.py, 20 features) mixes 8 user-metadata fields (five raw
counts, default_profile, profile_use_background_image, verified) with 12 derived features. To test
whether an account-age-normalised profile detector collapses chronologically, two subsets are fitted
here with everything else identical to round 1 (same feature code, same screen-name bigram model fitted
on each protocol's training users, RandomForestClassifier(n_estimators=100, random_state=run), sklearn
defaults, same splits, same runs 0-4):

  derived12 : the 12 derived features of Yang et al. Table 1 - tweet_freq, followers/friends/
              favourites/listed growth rate (count / user age in hours), followers_friends_ratio,
              screen_name_length, num_digits_in_screen_name, name_length, num_digits_in_name,
              description_length, screen_name_likelihood. No raw count, no verified flag, no
              default_profile / background-image flag.               (primary rate-only variant)
  rates5    : only the five age-normalised rates (tweet_freq and the four growth rates).
                                                                     (secondary, strictest variant)
Each subset under both probe definitions: ref2022 (2022-01-01 00:00 UTC) and latestcreated
(2020-09-04 07:55:38 UTC, the latest creation time among the 11,826 labelled accounts).

Protocols: pooled random_0..4, chrono, rolling_1..4 on the 11,746-account analysis set, and the
official split (fit on the 8,223 tweet-bearing official-train accounts; dev 2,350 / 2,365; test
1,173 / 1,183). Official: the four rate-only cells are compared on dev only, the dev choice is
written to r2_rates_official_dev_choice.json BEFORE any official-test prediction of these cells is
made; official-test labels are read only through data_io.official_test_labels (frozen-selection
guard). These rows are supplementary and were not part of the pre-registered Table 12 pools.

Bootstrap: pre-registered seed rule (analysis/boot.py, seed 20261130, B = 1,000 pooled / 2,000
official). Random protocol: mean of the five per-run lower/upper bounds (as outputs/bootstrap/
cell_ci.csv); fixed test sets: five-run-mean interval. Paired comparisons (rate-only minus the round-1
20-feature baseline, same probe, same users) share indices. The round-1 baseline predictions are read
from outputs/baseline_yang2020/preds (not refitted).

Outputs (outputs/baseline_yang2020/, new files only):
  preds_r2/<protocol>__YANGR_<subset>_<probe>__RF__run<k>.npz
  r2_rates_metrics_pooled.csv      per run
  r2_rates_summary.csv             five-run means + intervals, incl. the round-1 20-feature rows
  r2_rates_paired_vs_full.csv      rate-only minus 20-feature baseline (paired)
  r2_rates_random_to_chrono.csv    random -> chrono drop per variant with interval
  r2_rates_official_dev.csv, r2_rates_official_dev_choice.json, r2_rates_official_test.csv
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "analysis"))
import config as C  # noqa: E402
import yang2020 as Y  # noqa: E402

OUT = C.OUT / "baseline_yang2020"
PRED = OUT / "preds_r2"
SUBSETS = {
    "derived12": ["tweet_freq", "followers_growth_rate", "friends_growth_rate", "favourites_growth_rate",
                  "listed_growth_rate", "followers_friends_ratio", "screen_name_length",
                  "num_digits_in_screen_name", "name_length", "num_digits_in_name", "description_length",
                  "screen_name_likelihood"],
    "rates5": ["tweet_freq", "followers_growth_rate", "friends_growth_rate", "favourites_growth_rate",
               "listed_growth_rate"],
}
PROBES = ("ref2022", "latestcreated")
POOLED = [f"random_{r}" for r in C.RUNS] + ["chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"]
METRICS = ("macro_f1", "accuracy", "bot_f1", "mcc", "human_recall", "bot_recall", "balanced_accuracy")
_FEAT = {}


def feat(probe):
    if probe not in _FEAT:
        _FEAT[probe] = Y.static_features(probe)
    return _FEAT[probe]


def X_for(subset, probe, train_ids, eval_sets):
    f = feat(probe)
    cols = SUBSETS[subset]
    static = [c for c in cols if c != "screen_name_likelihood"]
    snl = Y.ScreenNameLikelihood().fit(f.loc[train_ids, "screen_name"].tolist()) \
        if "screen_name_likelihood" in cols else None

    def X(ids):
        m = f.loc[ids, static].to_numpy(dtype=np.float64)
        if snl is not None:
            m = np.hstack([m, snl.transform(f.loc[ids, "screen_name"].tolist())[:, None]])
        return m
    return X(train_ids), {k: X(v) for k, v in eval_sets.items()}


def cell(subset, probe):
    return f"YANGR_{subset}_{probe}"


def run_pooled():
    from features import labels
    from metrics import all_metrics
    from splits import load_split
    PRED.mkdir(parents=True, exist_ok=True)
    rows = []
    for subset in SUBSETS:
        for probe in PROBES:
            for sp_name in POOLED:
                sp = load_split("all", sp_name)
                prot, run_list = ("random", [int(sp_name.split("_")[1])]) if sp_name.startswith("random") \
                    else (sp_name, list(C.RUNS))
                Xtr, Xev = None, None
                for run in run_list:
                    p = PRED / f"{prot}__{cell(subset, probe)}__RF__run{run}.npz"
                    if not p.exists():
                        if Xtr is None:
                            Xtr, Xev = X_for(subset, probe, sp["train"], {"test": sp["test"]})
                        ytr, yte = labels(sp["train"]), labels(sp["test"])
                        t0 = time.time()
                        m = Y.make_model(run, n_jobs=16).fit(Xtr, ytr)
                        prob = m.predict_proba(Xev["test"])[:, 1]
                        np.savez(p, ids=np.array(sp["test"]), y=yte, pred=m.predict(Xev["test"]), score=prob,
                                 prob=prob, n_train=len(sp["train"]), n_features=Xtr.shape[1],
                                 fit_seconds=time.time() - t0)
                    z = np.load(p)
                    rows.append({"protocol": prot, "config": cell(subset, probe), "subset": subset, "probe": probe,
                                 "clf": "RF", "run": run, "n_train": int(z["n_train"]),
                                 "n_features": int(z["n_features"]),
                                 **all_metrics(z["y"], z["pred"], z["score"], z["prob"])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "r2_rates_metrics_pooled.csv", index=False)
    return df


def _load(prot, cfgname, run):
    if cfgname.startswith("YANGR_"):
        z = np.load(PRED / f"{prot}__{cfgname}__RF__run{run}.npz")
    else:
        z = np.load(OUT / "preds" / f"{prot}__{cfgname}__RF__run{run}.npz")
    return z


def summarise():
    import boot
    cells = [cell(s, p) for s in SUBSETS for p in PROBES] + [f"YANG_{p}" for p in PROBES]
    prots = ["random", "chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"]
    summ, paired, drops = [], [], []
    BS = {}
    for c in cells:
        for prot in prots:
            if prot == "random":
                pts, los, his, bsum = [], [], [], {m: 0 for m in METRICS}
                for run in C.RUNS:
                    z = _load("random", c, run)
                    W, _ = boot.weights(z["y"])
                    b = boot.boot_runs(z["y"], [z["pred"]], W)
                    pts.append(boot.point_runs(z["y"], [z["pred"]]))
                    los.append({m: np.percentile(b[m], 2.5) for m in METRICS})
                    his.append({m: np.percentile(b[m], 97.5) for m in METRICS})
                    for m in METRICS:
                        bsum[m] = bsum[m] + b[m] / len(C.RUNS)
                r = {"config": c, "protocol": prot, "interval": "mean of five per-run lower/upper bounds"}
                for m in METRICS:
                    r[m] = float(np.mean([q[m] for q in pts]))
                    r[m + "_sd_runs"] = float(np.std([q[m] for q in pts], ddof=1))
                    r[m + "_lo"] = float(np.mean([q[m] for q in los]))
                    r[m + "_hi"] = float(np.mean([q[m] for q in his]))
                BS[(c, prot)] = bsum
            else:
                zs = [_load(prot, c, run) for run in C.RUNS]
                y = zs[0]["y"]
                W, _ = boot.weights(y)
                b = boot.boot_runs(y, [z["pred"] for z in zs], W)
                pt = boot.point_runs(y, [z["pred"] for z in zs])
                per = [boot.point_runs(y, [z["pred"]]) for z in zs]
                r = {"config": c, "protocol": prot, "interval": "five-run mean"}
                for m in METRICS:
                    r[m] = pt[m]
                    r[m + "_sd_runs"] = float(np.std([q[m] for q in per], ddof=1))
                    r[m + "_lo"], r[m + "_hi"] = boot.ci(b[m])
                BS[(c, prot)] = b
            r["source_preds"] = "preds_r2 (round 2)" if c.startswith("YANGR_") else "preds (round 1, not refitted)"
            summ.append(r)
    # paired: rate-only minus round-1 20-feature baseline, same probe, same test users
    for s in SUBSETS:
        for p in PROBES:
            for prot in prots:
                a, b0 = cell(s, p), f"YANG_{p}"
                r = {"rate_only": a, "full_baseline": b0, "protocol": prot}
                for m in METRICS:
                    d = BS[(a, prot)][m] - BS[(b0, prot)][m]
                    va = [x for x in summ if x["config"] == a and x["protocol"] == prot][0][m]
                    vb = [x for x in summ if x["config"] == b0 and x["protocol"] == prot][0][m]
                    r[m] = va - vb
                    r[m + "_lo"], r[m + "_hi"] = boot.ci(d)
                r["interval"] = ("shared indices within each run; run-mean of resampled values"
                                 if prot == "random" else "shared indices, five-run mean")
                paired.append(r)
    # random -> chrono drop (independent resamples of two different test sets, as drops.csv)
    for c in cells:
        r = {"config": c}
        for m in METRICS:
            d = BS[(c, "random")][m] - BS[(c, "chrono")][m]
            vr = [x for x in summ if x["config"] == c and x["protocol"] == "random"][0][m]
            vc = [x for x in summ if x["config"] == c and x["protocol"] == "chrono"][0][m]
            r[m + "_random"], r[m + "_chrono"], r[m + "_drop"] = vr, vc, vr - vc
            r[m + "_drop_lo"], r[m + "_drop_hi"] = boot.ci(d)
        drops.append(r)
    pd.DataFrame(summ).to_csv(OUT / "r2_rates_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "r2_rates_paired_vs_full.csv", index=False)
    pd.DataFrame(drops).to_csv(OUT / "r2_rates_random_to_chrono.csv", index=False)
    return pd.DataFrame(summ)


def run_official():
    import boot
    import data_io
    from features import labels
    from metrics import all_metrics
    sys.path.insert(0, str(HERE.parent))
    from official import official_ids
    ids = official_ids()
    assert len(ids["train"]) == 8223
    dev_sets = {"dev": ids["dev"], "dev_tweetless": ids["dev_tweetless"]}
    ytr = labels(ids["train"])
    models = {}
    dev_rows = []
    for s in SUBSETS:
        for p in PROBES:
            Xtr, Xev = X_for(s, p, ids["train"], {**dev_sets, "test": ids["test"],
                                                   "test_tweetless": ids["test_tweetless"]})
            for run in C.RUNS:
                m = Y.make_model(run, n_jobs=16).fit(Xtr, ytr)
                models[(s, p, run)] = (m, Xev)
                yd = labels(ids["dev"])
                pd_ = m.predict(Xev["dev"])
                sd = m.predict_proba(Xev["dev"])[:, 1]
                dev_rows.append({"config": cell(s, p), "run": run, "dev_set": "dev_2350", **all_metrics(yd, pd_, sd)})
                ya = labels(ids["dev"] + ids["dev_tweetless"])
                pa = np.concatenate([pd_, m.predict(Xev["dev_tweetless"])])
                sa = np.concatenate([sd, m.predict_proba(Xev["dev_tweetless"])[:, 1]])
                dev_rows.append({"config": cell(s, p), "run": run, "dev_set": "dev_2365", **all_metrics(ya, pa, sa)})
    dv = pd.DataFrame(dev_rows)
    dv.to_csv(OUT / "r2_rates_official_dev.csv", index=False)
    g = dv[dv.dev_set == "dev_2350"].groupby("config")[["macro_f1", "mcc"]].mean()
    g["mf_r"], g["mcc_r"] = g.macro_f1.round(4), g.mcc.round(4)
    g = g.sort_values(["mf_r", "mcc_r"], ascending=False)
    choice = {"written_utc": datetime.now(timezone.utc).isoformat(),
              "rule": "highest dev_2350 five-run-mean Macro-F1 (4 d.p.), tie-break MCC; same rule as the "
                      "pre-registered baseline pool, applied to the rate-only cells (supplementary, not pre-registered)",
              "dev_choice_overall": g.index[0],
              "dev_choice_per_subset": {s: g[g.index.str.contains(f"_{s}_")].index[0] for s in SUBSETS},
              "dev_macro_f1_5run_mean": {k: float(v) for k, v in g.macro_f1.items()},
              "official_test_predicted_at_this_time": False}
    (OUT / "r2_rates_official_dev_choice.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    # ---- test, after the dev choice is on disk
    users = pd.read_parquet(C.CACHE / "users.parquet")
    lab = data_io.official_test_labels(users)
    y73 = np.array([lab[i] for i in ids["test"]])
    y83 = np.concatenate([y73, np.array([lab[i] for i in ids["test_tweetless"]])])
    W73, _ = boot.weights(y73, B=C.BOOT_B_TABLE12)
    W83, _ = boot.weights(y83, B=C.BOOT_B_TABLE12)
    trows = []
    PRED.mkdir(parents=True, exist_ok=True)
    for s in SUBSETS:
        for p in PROBES:
            P73, P83 = [], []
            for run in C.RUNS:
                m, Xev = models[(s, p, run)]
                a = m.predict(Xev["test"])
                b = m.predict(Xev["test_tweetless"])
                P73.append(a)
                P83.append(np.concatenate([a, b]))
                np.savez(PRED / f"official_test__{cell(s, p)}__RF__run{run}.npz", ids=np.array(ids["test"] + ids["test_tweetless"]),
                         pred=np.concatenate([a, b]), score=np.concatenate([m.predict_proba(Xev["test"])[:, 1],
                                                                             m.predict_proba(Xev["test_tweetless"])[:, 1]]))
            for n, y, P, W in ((1173, y73, P73, W73), (1183, y83, P83, W83)):
                pt, bs = boot.point_runs(y, P), boot.boot_runs(y, P, W)
                r = {"config": cell(s, p), "n_test": n,
                     "dev_choice_overall": cell(s, p) == choice["dev_choice_overall"],
                     "dev_choice_within_subset": cell(s, p) == choice["dev_choice_per_subset"][s]}
                for k in METRICS:
                    r[k] = pt[k]
                    r[k + "_lo"], r[k + "_hi"] = boot.ci(bs[k])
                trows.append(r)
    pd.DataFrame(trows).to_csv(OUT / "r2_rates_official_test.csv", index=False)


if __name__ == "__main__":
    a = sys.argv[1:] or ["pooled", "summary", "official"]
    if "pooled" in a:
        run_pooled()
    if "summary" in a:
        s = summarise()
        print(s[["config", "protocol", "macro_f1", "macro_f1_lo", "macro_f1_hi", "human_recall",
                 "balanced_accuracy"]].round(4).to_string())
    if "official" in a:
        run_official()
        print(pd.read_csv(OUT / "r2_rates_official_test.csv")[["config", "n_test", "macro_f1", "accuracy",
                                                              "bot_f1", "human_recall"]].round(4).to_string())
