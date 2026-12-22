"""E1: comparison of the from-scratch pipeline with the previous version on the train.json subset.

Old values are transcribed from r1/cas-dc-sample.tex (read-only; line numbers given). They are
sanity references only and never enter the paper as results. New values are read from
outputs/cache/ and outputs/repro/ (main = concat grid, meanpool = mean-pooled text grid).
Outputs: outputs/repro/repro_comparison.csv, outputs/repro/repro_summary.json,
         outputs/repro/prevalence_matched.csv, outputs/repro/derived.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from metrics import all_metrics  # noqa: E402

R = C.OUT / "repro"
CLFN = {"Logistic Regression": "LR", "Linear SVM": "SVM", "Random Forest": "RF", "XGBoost": "XGB",
        "MLP": "MLP"}

# ------------------------------------------------------------------ old values (r1 tex)
TABLE6 = {  # r1 l. 523-549: protocol -> config -> (model, macro, sd, bot_f1, human_f1)
    "random": {
        "F1": ("MLP", .7195, .0185, .7666, .6723), "F2": ("XGBoost", .5747, .0122, .6914, .4581),
        "F3": ("MLP", .8034, .0090, .8621, .7447), "F4": ("XGBoost", .7199, .0066, .7811, .6586),
        "F5": ("Linear SVM", .7982, .0069, .8604, .7359), "F6": ("MLP", .7451, .0085, .8115, .6787),
        "F7": ("MLP", .8022, .0072, .8607, .7437), "F8": ("MLP", .7227, .0141, .7657, .6798),
        "F9": ("XGBoost", .8581, .0085, .8863, .8300), "F10": ("XGBoost", .7925, .0131, .8268, .7581),
        "F11": ("XGBoost", .8590, .0091, .8872, .8308), "F12": ("MLP", .8228, .0102, .8656, .7800),
        "F13": ("XGBoost", .8545, .0068, .8826, .8265)},
    "chrono": {
        "F1": ("Random Forest", .6960, .0034, .8038, .5883), "F2": ("XGBoost", .5801, .0032, .7414, .4187),
        "F3": ("Random Forest", .5320, .0088, .8074, .2565), "F4": ("XGBoost", .5274, .0016, .7949, .2599),
        "F5": ("Linear SVM", .4924, .0000, .8220, .1629), "F6": ("XGBoost", .5269, .0048, .8016, .2522),
        "F7": ("Random Forest", .5047, .0018, .8146, .1948), "F8": ("Random Forest", .6941, .0047, .8042, .5841),
        "F9": ("Random Forest", .7348, .0041, .8595, .6101), "F10": ("Random Forest", .7146, .0016, .8328, .5964),
        "F11": ("Random Forest", .7320, .0073, .8596, .6044), "F12": ("MLP", .5869, .0186, .8291, .3448),
        "F13": ("XGBoost", .7399, .0019, .8648, .6151)},
}
TABLE5 = {  # r1 l. 435-453 (all metrics; means)
    ("random", "F11", "XGB"): dict(accuracy=.8647, macro_f1=.8590, bot_f1=.8872, human_f1=.8308,
                                   bot_precision=.8359, bot_recall=.9454),
    ("chrono", "F13", "XGB"): dict(accuracy=.7999, macro_f1=.7399, bot_f1=.8648, human_f1=.6151,
                                   bot_precision=.7977, bot_recall=.9442),
}
TABLE8 = {  # r1 l. 604-614: (protocol, clf) -> (concat, meanpool)
    ("random", "SVM"): (.7029, .7499), ("random", "LR"): (.7068, .7583), ("random", "MLP"): (.7195, .7556),
    ("random", "RF"): (.6841, .7410), ("random", "XGB"): (.7139, .7669),
    ("chrono", "SVM"): (.6587, .6944), ("chrono", "LR"): (.6575, .7137), ("chrono", "MLP"): (.6828, .7174),
    ("chrono", "RF"): (.6960, .7205), ("chrono", "XGB"): (.6934, .7335),
}
TABLE9 = {  # r1 l. 634-637: fold -> (macro, bot_f1, human_f1), XGBoost, F13
    1: (.8207, .8953, .7460), 2: (.8314, .9149, .7480), 3: (.7774, .8868, .6680), 4: (.7100, .8447, .5753)}
TABLE10 = {  # r1 l. 656-684: clf -> (full F13, full without verification)
    "LR": (.7016, .6814), "SVM": (.6989, .6829), "RF": (.7348, .7180), "XGB": (.7399, .7192),
    "MLP": (.7330, .7009)}
TABLE11 = {  # r1 l. 710-723: clf -> {"orig": (...), "matched": (...)}: BAcc, MacroF1, BotF1, HumF1, AUROC, AUPRC
    "SVM": {"orig": (.6886, .6989, .8289, .5690, .7791, .8618), "matched": (.6889, .6845, .7586, .6104, .7797, .7774)},
    "LR": {"orig": (.6903, .7016, .8328, .5705, .7874, .8708), "matched": (.6906, .6856, .7618, .6095, .7880, .7916)},
    "MLP": {"orig": (.7194, .7330, .8506, .6154, .8174, .8888), "matched": (.7193, .7163, .7829, .6497, .8178, .8180)},
    "RF": {"orig": (.7162, .7348, .8610, .6087, .8089, .8805), "matched": (.7164, .7105, .7890, .6321, .8089, .8047)},
    "XGB": {"orig": (.7202, .7399, .8648, .6151, .8281, .8966), "matched": (.7205, .7146, .7928, .6363, .8286, .8303)},
}
T11COLS = ("balanced_accuracy", "macro_f1", "bot_f1", "human_f1", "auroc", "auprc")
TABLE7 = {  # r1 l. 572-578: comparison -> (random range, chrono range)
    ("F8", "F1"): ((.0010, .0044), (-.0062, .0009)), ("F9", "F1"): ((.1164, .1622), (.0346, .0499)),
    ("F10", "F1"): ((.0038, .0786), (-.0079, .0185)), ("F11", "F9"): ((-.0032, .0009), (-.0127, .0021)),
    ("F11", "F10"): ((.0665, .1104), (.0174, .0576)), ("F13", "F11"): ((-.0045, .0029), (-.0078, .0204)),
    ("F3", "F6"): ((.0583, .0729), (-.0291, .0101)),
}
CONFUSION = {  # r1 l. 481, 501: run 0
    ("random", "F11", "XGB"): dict(tn=530, n_h=719, tp=884, n_b=926),
    ("chrono", "F13", "XGB"): dict(tn=259, n_h=530, tp=1059, n_b=1115, macro_f1=.7396),
}
CALIB = {"orig": {"brier": (.1818, .0112), "ece": (.1551, .0327)},   # r1 l. 730 (MLP, F13, chrono)
         "matched": {"brier": (.2279, .0130), "ece": (.2059, .0277)}}
OVERLAP_SENS = (.0087, .0217)   # r1 l. 375: Macro-F1 reduction range, 5 classifiers (F13 assumed)
RHO = 0.41                      # r1 l. 554


def tol_flag(diff, tol):
    return "ok" if abs(diff) <= tol else ("near" if abs(diff) <= 0.03 else "DEVIATION")


def cellmeans(df):
    g = df.groupby(["protocol", "config", "clf"])
    return g.mean(numeric_only=True), g.std(numeric_only=True, ddof=1)


def main():
    rows = []

    def add(group, item, old, new, tol, src_old, src_new, kind):
        diff = None if (old is None or new is None or isinstance(old, str)) else new - old
        if tol == "exact":
            status = "match" if old == new else "MISMATCH"
        elif tol == "info" or diff is None:
            status = "info" if old is None or old != new else "same"
        else:
            status = tol_flag(diff, tol)
        rows.append(dict(group=group, item=item, old=old, new=new,
                         diff=None if diff is None else round(diff, 4), tolerance=tol, status=status,
                         kind=kind, source_old=src_old, source_new=src_new))

    # ---------------- exact rows: data and splits
    st = json.load(open(C.CACHE / "dataset_stats.json"))["per_file"]["train"]
    s = "outputs/cache/dataset_stats.json"
    for k, v in [("n_accounts", 8278), ("tweetless", 55), ("tweetless_bots", 15), ("tweetless_humans", 40),
                 ("kept", 8223), ("kept_bots", 4631), ("kept_humans", 3592),
                 ("tweets_per_user_min", 1), ("tweets_per_user_max", 201)]:
        add("data", k, v, st[k], "exact", "r1 l.264-266, 278", s, "exact")
    add("data", "tweets_per_user_mean (2 dp)", 170.06, round(st["tweets_per_user_mean"], 2), "exact", "r1 l.278", s, "exact")
    add("data", "tweets_per_user_median", 200.0, st["tweets_per_user_median"], "exact", "r1 l.278", s, "exact")
    sm = json.load(open(C.CACHE / "splits" / "train_subset" / "_summary.json"))
    s = "outputs/cache/splits/train_subset/_summary.json"
    exp = {"random_0": ((6578, 3705, 2873), (1645, 926, 719)), "chrono": ((6578, 3516, 3062), (1645, 1115, 530)),
           "rolling_1": ((4933, 2380, 2553), (823, 544, 279)), "rolling_2": ((5756, 2924, 2832), (822, 592, 230)),
           "rolling_3": ((6578, 3516, 3062), (822, 574, 248)), "rolling_4": ((7400, 4090, 3310), (823, 541, 282))}
    for k, (a, b) in exp.items():
        for part, want in (("train", a), ("test", b)):
            got = (sm[k][part]["n"], sm[k][part]["bots"], sm[k][part]["humans"])
            add("splits", f"{k} {part} n/bots/humans", "/".join(map(str, want)), "/".join(map(str, got)),
                "exact", "r1 l.371-373, Table 4, Table 9", s, "exact")
    for r in range(1, 5):
        add("splits", f"random_{r} test n/bots/humans", "1645/926/719",
            "/".join(map(str, (sm[f"random_{r}"]["test"][x] for x in ("n", "bots", "humans")))),
            "exact", "r1 Table 4", s, "exact")
    add("splits", "chrono latest train timestamp", "2017-11-21 17:27:24",
        sm["chrono"]["train"]["created_max"][:19], "exact", "r1 l.371", s, "exact")
    add("splits", "chrono earliest test timestamp", "2017-11-21 21:22:09",
        sm["chrono"]["test"]["created_min"][:19], "exact", "r1 l.371", s, "exact")
    for k, d in {"rolling_1": "2014-03-11", "rolling_2": "2016-01-11", "rolling_3": "2017-11-21",
                 "rolling_4": "2019-08-27"}.items():
        add("splits", f"{k} test start date", d, sm[k]["test"]["created_min"][:10], "exact", "r1 Table 9", s, "exact")
    # overlap audit
    ov = json.load(open(R / "overlap_audit_train_subset_chrono.json"))
    s = "outputs/repro/overlap_audit_train_subset_chrono.json (ws_lower)"
    for k, v in [("n_shared", 6154), ("n_unique_test_texts", 199286), ("n_shared_retweets", 6056),
                 ("affected_test_users", 734), ("remaining_test_users", 911), ("remaining_bots", 553),
                 ("remaining_humans", 358)]:
        add("overlap", k, v, ov["ws_lower"][k], "exact", "r1 l.375", s, "exact")
    add("overlap", "share_pct (3 dp)", 3.088, round(ov["ws_lower"]["share_pct"], 3), "exact", "r1 l.375", s, "exact")

    # ---------------- model cells
    main_m = pd.read_csv(R / "main" / "metrics.csv")
    mean, sd = cellmeans(main_m)
    s = "outputs/repro/main/metrics.csv"
    # F5 deterministic exact
    for clf in C.CLASSIFIERS:
        r = mean.loc[("chrono", "F5", clf)]
        add("F5", f"chrono F5 {clf} macro/bot/human F1",
            "0.4924/0.8220/0.1629", f"{r.macro_f1:.4f}/{r.bot_f1:.4f}/{r.human_f1:.4f}", "exact",
            "r1 Table 6, l.689", s, "exact")
        add("F5", f"chrono F5 {clf} predicted human (tn+fn)", 47, int(round(r.tn + r.fn)), "exact", "r1 l.689", s, "exact")
    # Table 10
    for clf, (full, nover) in TABLE10.items():
        det = clf in ("LR", "SVM")
        tol = 0.005 if det else 0.015
        kind = "deterministic" if det else "stochastic"
        add("Table10", f"chrono F13 {clf}", full, round(mean.loc[("chrono", "F13", clf)].macro_f1, 4), tol, "r1 Table 10", s, kind)
        add("Table10", f"chrono F13noVer {clf}", nover, round(mean.loc[("chrono", "F13noVer", clf)].macro_f1, 4), tol, "r1 Table 10", s, kind)
    # Table 8 concat column (meanpool column below)
    mp = None
    if (R / "meanpool" / "metrics.csv").exists():
        mp_m = pd.read_csv(R / "meanpool" / "metrics.csv")
        mp, _ = cellmeans(mp_m)
    for (prot, clf), (cc, mm) in TABLE8.items():
        det = prot == "chrono" and clf in ("LR", "SVM")
        tol = 0.005 if det else 0.015
        kind = "deterministic" if det else "stochastic"
        add("Table8", f"{prot} F1 concat {clf}", cc, round(mean.loc[(prot, "F1", clf)].macro_f1, 4), tol, "r1 Table 8", s, kind)
        if mp is not None:
            add("Table8", f"{prot} F1 meanpool {clf}", mm, round(mp.loc[(prot, "F1", clf)].macro_f1, 4), tol,
                "r1 Table 8", "outputs/repro/meanpool/metrics.csv", kind)
    # Table 6 best per configuration (test-selected maximum)
    for prot, cfgs in TABLE6.items():
        for cfg, (model, mac, sdv, bf, hf) in cfgs.items():
            sub = mean.loc[prot].loc[cfg]
            best = sub.macro_f1.idxmax()
            r = sub.loc[best]
            add("Table6", f"{prot} {cfg} best Macro-F1 (old {CLFN[model]}, new {best})", mac, round(r.macro_f1, 4),
                0.015, "r1 Table 6", s, "stochastic")
            add("Table6", f"{prot} {cfg} same-classifier Macro-F1 ({CLFN[model]})", mac,
                round(sub.loc[CLFN[model]].macro_f1, 4), 0.015, "r1 Table 6", s,
                "deterministic" if (prot == "chrono" and CLFN[model] in ("LR", "SVM")) else "stochastic")
            add("Table6", f"{prot} {cfg} best classifier", CLFN[model], best, "info", "r1 Table 6", s, "info")
    # Table 5
    for (prot, cfg, clf), vals in TABLE5.items():
        r = mean.loc[(prot, cfg, clf)]
        for k, v in vals.items():
            add("Table5", f"{prot} {cfg} {clf} {k}", v, round(r[k], 4), 0.015, "r1 Table 5", s, "stochastic")
    # Table 9 rolling
    for fold, (mac, bf, hf) in TABLE9.items():
        r = mean.loc[(f"rolling_{fold}", "F13", "XGB")]
        add("Table9", f"fold {fold} F13 XGB Macro-F1", mac, round(r.macro_f1, 4), 0.015, "r1 Table 9", s, "stochastic")
        add("Table9", f"fold {fold} F13 XGB Human-F1", hf, round(r.human_f1, 4), 0.015, "r1 Table 9", s, "stochastic")
        sub = mean.loc[f"rolling_{fold}"].loc["F13"]
        add("Table9", f"fold {fold} best classifier", "XGB", sub.macro_f1.idxmax(), "info", "r1 Table 9", s, "info")
    # Table 7 ranges (paired within-classifier deltas, five-run means)
    piv = main_m.pivot_table(index=["protocol", "clf", "run"], columns="config", values="macro_f1")
    for (a, b), (rr, cr) in TABLE7.items():
        for prot, rng in (("random", rr), ("chrono", cr)):
            d = (piv.loc[prot][a] - piv.loc[prot][b]).groupby("clf").mean()
            det = "stochastic"
            add("Table7", f"{prot} {a}-{b} range low", rng[0], round(d.min(), 4), 0.015, "r1 Table 7", s, det)
            add("Table7", f"{prot} {a}-{b} range high", rng[1], round(d.max(), 4), 0.015, "r1 Table 7", s, det)
            if prot == "chrono":
                for clf in ("LR", "SVM"):
                    add("Table7", f"chrono {a}-{b} {clf} (deterministic; old value not reported per classifier)",
                        None, round(d.loc[clf], 4), "info", "-", s, "info")
    # Spearman rho of best-per-config orderings
    from scipy.stats import spearmanr
    br = [mean.loc["random"].loc[c].macro_f1.max() for c in C.MAIN_CONFIGS]
    bc = [mean.loc["chrono"].loc[c].macro_f1.max() for c in C.MAIN_CONFIGS]
    rho = spearmanr(br, bc).statistic
    add("ranks", "Spearman rho best-per-config random vs chrono", RHO, round(rho, 2), 0.15, "r1 l.554", s, "stochastic")

    # ---------------- confusion run 0
    for (prot, cfg, clf), v in CONFUSION.items():
        z = np.load(R / "main" / "preds" / f"{prot}__{cfg}__{clf}__run0.npz")
        m = all_metrics(z["y"], z["pred"])
        add("confusion", f"{prot} {cfg} {clf} run0 humans correct (of {v['n_h']})", v["tn"], m["tn"], "info", "r1 l.501", "preds npz", "stochastic")
        add("confusion", f"{prot} {cfg} {clf} run0 bots correct (of {v['n_b']})", v["tp"], m["tp"], "info", "r1 l.501", "preds npz", "stochastic")
        if "macro_f1" in v:
            add("confusion", f"{prot} {cfg} {clf} run0 Macro-F1", v["macro_f1"], round(m["macro_f1"], 4), 0.015, "r1 l.481", "preds npz", "stochastic")

    # ---------------- prevalence matched (Table 11) + MLP calibration
    pm_rows = []
    for clf in C.CLASSIFIERS:
        accs = {"orig": [], "matched": []}
        for run in C.RUNS:
            z = np.load(R / "main" / "preds" / f"chrono__F13__{clf}__run{run}.npz")
            y, pred, sc = z["y"], z["pred"], z["score"]
            prob = None if clf == "SVM" else z["prob"]
            accs["orig"].append(all_metrics(y, pred, sc, prob))
            hum = np.where(y == 0)[0]
            bots = np.where(y == 1)[0]
            for k in range(100):
                rng = np.random.default_rng(1000 * run + k)
                sel = np.concatenate([hum, rng.choice(bots, size=609, replace=False)])
                accs["matched"].append(all_metrics(y[sel], pred[sel], sc[sel], None if prob is None else prob[sel]))
        for ev in ("orig", "matched"):
            dfm = pd.DataFrame(accs[ev])
            if ev == "matched":   # mean over draws within run, then over runs
                dfm["run"] = np.repeat(C.RUNS, 100)
                per_run = dfm.groupby("run").mean(numeric_only=True)
            else:
                per_run = dfm
            row = {"clf": clf, "evaluation": ev, **per_run.mean(numeric_only=True).to_dict()}
            if clf == "MLP":
                row["brier_sd"] = per_run["brier"].std(ddof=1)
                row["ece_sd"] = per_run["ece"].std(ddof=1)
            pm_rows.append(row)
            for i, col in enumerate(T11COLS):
                old = TABLE11[clf][ev][i]
                det = clf in ("LR", "SVM")
                add("Table11", f"{clf} {ev} {col}", old, round(row[col], 4), 0.005 if det else 0.015,
                    "r1 Table 11", "outputs/repro/prevalence_matched.csv",
                    "deterministic" if det else "stochastic")
            if clf == "MLP":
                for met in ("brier", "ece"):
                    add("calibration", f"MLP {ev} {met}", CALIB[ev][met][0], round(row[met], 4), 0.015,
                        "r1 l.730", "outputs/repro/prevalence_matched.csv", "stochastic")
    pd.DataFrame(pm_rows).to_csv(R / "prevalence_matched.csv", index=False)

    # ---------------- overlap sensitivity (F13 chrono, test users without shared texts)
    rem = set(ov["ws_lower"]["_remaining_ids"])
    red = {}
    for clf in C.CLASSIFIERS:
        full, sub = [], []
        for run in C.RUNS:
            z = np.load(R / "main" / "preds" / f"chrono__F13__{clf}__run{run}.npz")
            msk = np.array([i in rem for i in z["ids"]])
            full.append(all_metrics(z["y"], z["pred"])["macro_f1"])
            sub.append(all_metrics(z["y"][msk], z["pred"][msk])["macro_f1"])
        red[clf] = float(np.mean(full) - np.mean(sub))
    add("overlap", "sensitivity: Macro-F1 reduction min (F13, 5 clf)", OVERLAP_SENS[0], round(min(red.values()), 4),
        0.015, "r1 l.375", "derived.json", "stochastic")
    add("overlap", "sensitivity: Macro-F1 reduction max (F13, 5 clf)", OVERLAP_SENS[1], round(max(red.values()), 4),
        0.015, "r1 l.375", "derived.json", "stochastic")

    df = pd.DataFrame(rows)
    df.to_csv(R / "repro_comparison.csv", index=False)
    derived = {"overlap_sensitivity_reduction": red, "spearman_rho_best_per_config": rho,
               "best_random": dict(zip(C.MAIN_CONFIGS, br)), "best_chrono": dict(zip(C.MAIN_CONFIGS, bc))}
    json.dump(derived, open(R / "derived.json", "w"), indent=2)
    summ = df.groupby(["kind", "status"]).size().unstack(fill_value=0)
    print(summ.to_string())
    tolrows = df[df.tolerance.apply(lambda t: isinstance(t, float))].copy()
    tolrows["absdiff"] = tolrows["diff"].abs()
    top = tolrows.sort_values("absdiff", ascending=False).head(12)
    print(top[["group", "item", "old", "new", "diff", "status"]].to_string())
    out = {"counts": {f"{k[0]}|{k[1]}": int(v) for k, v in summ.stack().items()},
           "largest_deviations": top[["group", "item", "old", "new", "diff", "status"]].to_dict("records")}
    json.dump(out, open(R / "repro_summary.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
