"""E3 audits on the pooled 11,746-account data.

  --part stats      Table 4 statistics (splits, class counts, boundaries, ties, matched counts, dims)
  --part overlap    exact-text overlap audit (chrono) + excluded-user sensitivity (F13 and all configs)
  --part prevalence prevalence-matched chronological evaluation (Table 11) + MLP calibration (Brier, ECE)
  --part confusion  run-0 confusion matrices of the best random and best chronological cell (Figs 3, 4)
  --part tsne       t-SNE of F1, F7, F8, F13 (Fig. 2)
Outputs: outputs/audits/*.json|csv, outputs/figs/*.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, load  # noqa: E402
from metrics import all_metrics  # noqa: E402
from splits import load_split  # noqa: E402

AUD = C.OUT / "audits"
FIG = C.OUT / "figs"


def part_stats():
    summ = json.load(open(C.CACHE / "splits" / "all" / "_summary.json"))
    offs = json.load(open(C.CACHE / "splits" / "official" / "_summary.json"))
    ds = json.load(open(C.CACHE / "dataset_stats.json"))
    ch = summ["chrono"]
    nb_m = int(round(ch["test"]["humans"] * ch["train"]["bots"] / ch["train"]["humans"]))
    out = {
        "pooled": ds["pooled"], "per_file": ds["per_file"],
        "newest_pooled_quintile_share": ds["newest_pooled_quintile_share"],
        "created_at_ties_total": ds["created_at_ties_total"],
        "random_runs": {k: {p: {x: summ[k][p][x] for x in ("n", "bots", "humans")} for p in ("train", "test")}
                        for k in summ if k.startswith("random")},
        "chrono": {p: {x: ch[p][x] for x in ("n", "bots", "humans", "bot_share", "created_min", "created_max")}
                   for p in ("train", "test")},
        "chrono_tie_moved": ch.get("tie_moved", 0),
        "rolling": {k: {p: {x: summ[k][p][x] for x in ("n", "bots", "humans", "created_min", "created_max")}
                        for p in ("train", "test")} | {"tie_moved": summ[k].get("tie_moved", 0)}
                    for k in summ if k.startswith("rolling")},
        "official": offs,
        "prevalence_matched": {"test_humans": ch["test"]["humans"], "sampled_bots": nb_m,
                               "rule": "round(test humans x train bots / train humans)",
                               "matched_bot_share": nb_m / (nb_m + ch["test"]["humans"]),
                               "train_bot_share": ch["train"]["bot_share"]},
        "dims": {"text": 768, "ner": 5, "metadata": 6, "activity": 2, "full_F13": 781},
    }
    AUD.mkdir(parents=True, exist_ok=True)
    (AUD / "table4_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("chrono", "prevalence_matched")}, indent=1))


def part_overlap():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from overlap_audit import audit
    res = audit("all", "chrono")
    AUD.mkdir(parents=True, exist_ok=True)
    rem = set(res["ws_lower"]["_remaining_ids"])
    with open(AUD / "overlap_audit_all_chrono.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    rows = []
    for cfg in C.MAIN_CONFIGS:
        for clf in C.CLASSIFIERS:
            full, sub, hr_full, hr_sub = [], [], [], []
            for run in C.RUNS:
                z = load("concat", "chrono", cfg, clf, run)
                msk = np.array([i in rem for i in z["ids"]])
                a, b = all_metrics(z["y"], z["pred"]), all_metrics(z["y"][msk], z["pred"][msk])
                full.append(a["macro_f1"]); sub.append(b["macro_f1"])
                hr_full.append(a["human_recall"]); hr_sub.append(b["human_recall"])
            rows.append({"config": cfg, "clf": clf, "macro_f1_all": np.mean(full),
                         "macro_f1_without_overlap": np.mean(sub),
                         "diff_without_minus_all": np.mean(sub) - np.mean(full),
                         "human_recall_all": np.mean(hr_full), "human_recall_without_overlap": np.mean(hr_sub)})
    df = pd.DataFrame(rows)
    df.to_csv(AUD / "overlap_sensitivity_chrono.csv", index=False)
    print({k: v for k, v in res["ws_lower"].items() if not k.startswith("_")})
    print(df[df.config == "F13"].round(4).to_string())


def part_prevalence():
    summ = json.load(open(C.CACHE / "splits" / "all" / "_summary.json"))["chrono"]
    rows = []
    for clf in C.CLASSIFIERS:
        orig, matched_runs = [], []
        for run in C.RUNS:
            z = load("concat", "chrono", "F13", clf, run)
            y, pred, sc = z["y"], z["pred"], z["score"]
            prob = None if clf == "SVM" else z["prob"]
            orig.append(all_metrics(y, pred, sc, prob))
            hum = np.where(y == 0)[0]
            bots = np.where(y == 1)[0]
            nb = int(round(len(hum) * summ["train"]["bots"] / summ["train"]["humans"]))
            draws = []
            for k in range(100):
                rng = np.random.default_rng(1000 * run + k)
                sel = np.concatenate([hum, rng.choice(bots, size=nb, replace=False)])
                draws.append(all_metrics(y[sel], pred[sel], sc[sel], None if prob is None else prob[sel]))
            matched_runs.append(pd.DataFrame(draws).mean(numeric_only=True))
        for ev, per_run in (("original", pd.DataFrame(orig)), ("matched", pd.DataFrame(matched_runs))):
            r = {"clf": clf, "evaluation": ev, **per_run.mean(numeric_only=True).to_dict()}
            for c in ("macro_f1", "balanced_accuracy", "human_recall", "brier", "ece"):
                if c in per_run:
                    r[c + "_sd"] = per_run[c].std(ddof=1)
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(AUD / "prevalence_matched.csv", index=False)
    cal = df[df.clf == "MLP"][["evaluation", "brier", "brier_sd", "ece", "ece_sd"]]
    cal.to_csv(AUD / "mlp_calibration.csv", index=False)
    print(df[["clf", "evaluation", "balanced_accuracy", "macro_f1", "bot_f1", "human_f1", "auroc", "auprc"]].round(4).to_string())
    print(cal.round(4).to_string())


def _confusion_png(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
    ax.imshow(cm, cmap="Blues")
    labels = ["Human", "Bot"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def part_confusion():
    bp = pd.read_csv(C.OUT / "main_grid" / "best_per_protocol_concat.csv")
    FIG.mkdir(parents=True, exist_ok=True)
    out = {}
    for prot, fname in (("random", "fig3_confusion_random.png"), ("chrono", "fig4_confusion_temporal.png")):
        r = bp[(bp.protocol == prot) & (bp["rank"] == 1)].iloc[0]
        z = load("concat", prot, r.config, r.clf, 0)
        m = all_metrics(z["y"], z["pred"])
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        nh, nb = m["tn"] + m["fp"], m["tp"] + m["fn"]
        hr = m["tn"] / nh
        out[prot] = {"config": r.config, "clf": r.clf, "run": 0, "tn": m["tn"], "fp": m["fp"], "fn": m["fn"],
                     "tp": m["tp"], "n_humans": nh, "n_bots": nb, "macro_f1": m["macro_f1"],
                     "human_recall": hr, "bot_recall": m["bot_recall"],
                     "human_fpr_as_bot": m["fp"] / nh,
                     "human_recall_binomial_halfwidth_95": 1.96 * np.sqrt(hr * (1 - hr) / nh)}
        _confusion_png(cm, f"{'Random' if prot == 'random' else 'Chronological'}: {r.config}, {C.CLF_NAMES[r.clf]}, run 0",
                       FIG / fname)
    (AUD / "confusion_run0.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))


def part_confusion_f13():
    """Stage 6: run-0 confusion matrices of one fixed cell (F13 XGBoost) in both protocols, for
    continuity with the previous version (Figs 3, 4). The cell is fixed in advance, not test-selected
    per protocol; in the chronological protocol it ties with F9 RF at four decimals (five-run mean)."""
    FIG.mkdir(parents=True, exist_ok=True)
    out = {}
    for prot, fname in (("random", "fig3_confusion_random_F13XGB.png"),
                        ("chrono", "fig4_confusion_temporal_F13XGB.png")):
        z = load("concat", prot, "F13", "XGB", 0)
        m = all_metrics(z["y"], z["pred"])
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        nh, nb = m["tn"] + m["fp"], m["tp"] + m["fn"]
        hr = m["tn"] / nh
        out[prot] = {"config": "F13", "clf": "XGB", "run": 0, "tn": m["tn"], "fp": m["fp"], "fn": m["fn"],
                     "tp": m["tp"], "n_humans": nh, "n_bots": nb, "macro_f1": m["macro_f1"],
                     "human_recall": hr, "bot_recall": m["bot_recall"],
                     "human_fpr_as_bot": m["fp"] / nh,
                     "human_recall_binomial_halfwidth_95": 1.96 * np.sqrt(hr * (1 - hr) / nh)}
        _confusion_png(cm, f"{'Random' if prot == 'random' else 'Chronological'}: F13 Full, XGBoost, run 0",
                       FIG / fname)
    (AUD / "confusion_run0_F13XGB.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))


def part_tsne():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    from features import FeatureStore, labels
    fs = FeatureStore()
    sp = load_split("all", "chrono")
    ids = sp["train"] + sp["test"]
    is_test = np.array([False] * len(sp["train"]) + [True] * len(sp["test"]))
    y = labels(ids)
    FIG.mkdir(parents=True, exist_ok=True)
    cfgs = [("F1", "F1 Text"), ("F7", "F7 Metadata+Activity"), ("F8", "F8 Text+NER"), ("F13", "F13 Full")]
    coords = {}
    for cfg, _ in cfgs:
        cache = AUD / f"tsne_{cfg}.npy"
        if cache.exists():
            coords[cfg] = np.load(cache)
            continue
        X = StandardScaler().fit_transform(fs.X(cfg, ids))
        ts = TSNE(n_components=2, perplexity=30, early_exaggeration=12, learning_rate=200, init="pca",
                  max_iter=1000, metric="euclidean", random_state=C.TSNE_SEED, n_jobs=8)
        coords[cfg] = ts.fit_transform(X)
        np.save(cache, coords[cfg])
        print(cfg, "done", flush=True)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=200)
    for ax, (cfg, title) in zip(axes, cfgs):
        xy = coords[cfg]
        for cls, col in ((0, "#d62728"), (1, "#2ca02c")):
            for tst, mk in ((False, "o"), (True, "^")):
                m = (y == cls) & (is_test == tst)
                ax.scatter(xy[m, 0], xy[m, 1], s=1.5 if not tst else 2.5, c=col, marker=mk, alpha=0.45,
                           linewidths=0)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#d62728", marker="o", ls="", label="Human, chrono-train"),
         Line2D([], [], color="#d62728", marker="^", ls="", label="Human, chrono-test"),
         Line2D([], [], color="#2ca02c", marker="o", ls="", label="Bot, chrono-train"),
         Line2D([], [], color="#2ca02c", marker="^", ls="", label="Bot, chrono-test")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "fig2_tsne.png")
    meta = {"n_users": len(ids), "n_chrono_train": len(sp["train"]), "n_chrono_test": len(sp["test"]),
            "settings": "StandardScaler per configuration; TSNE(perplexity=30, early_exaggeration=12, "
                        "learning_rate=200, init='pca', max_iter=1000, metric='euclidean', random_state=42)"}
    (AUD / "tsne_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", required=True)
    a = ap.parse_args()
    AUD.mkdir(parents=True, exist_ok=True)
    for p in a.part:
        globals()[f"part_{p}"]()
