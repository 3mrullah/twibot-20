"""E9: ablation-transfer (rank-transfer) audit, random vs chronological and random vs each rolling fold.

Pre-registered (claims_criteria.json, E9_transfer_audit): per-classifier Spearman rho and Kendall tau of
the 13 configurations (5 values each), best_cell rho, top-3 and top-5 overlap, per-configuration drop
with user-level bootstrap interval (outputs/bootstrap/drops.csv), overstatement = random standalone
gain minus chronological standalone gain per feature group (gain = configuration minus F1 for groups
added to Text; standalone value for single groups). Descriptive only.
Bootstrap intervals for the rank statistics and overstatement: each resample recomputes all 65 cell
values (random: mean over the five runs of the per-run resampled value; fixed test sets: resampled
five-run mean), then the statistic.
Outputs: outputs/transfer_audit/rank_transfer.csv, overstatement.csv, topk.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boot  # noqa: E402
from common import C, load  # noqa: E402

OUT = C.OUT / "transfer_audit"
CFGS = C.MAIN_CONFIGS
TARGETS = ["chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"]
GROUPS_ADDED = {"NER (F8-F1)": ("F8", "F1"), "Metadata (F9-F1)": ("F9", "F1"), "Activity (F10-F1)": ("F10", "F1")}
GROUPS_ALONE = {"NER alone (F2)": "F2", "Metadata alone (F3)": "F3", "Activity alone (F4)": "F4",
                "Verification alone (F5)": "F5", "Metadata w/o verification (F6)": "F6",
                "Metadata+Activity (F7)": "F7", "Text alone (F1)": "F1"}


def boot_arrays(metric="macro_f1"):
    """{(protocol, cfg, clf): (point, (B,) array)} for random and the fixed test sets."""
    res = {}
    for cfg in CFGS:
        for clf in C.CLASSIFIERS:
            acc_b, acc_p = 0, 0
            for run in C.RUNS:
                z = load("concat", "random", cfg, clf, run)
                W, _ = boot.weights(z["y"])
                acc_b = acc_b + boot.boot_runs(z["y"], [z["pred"]], W)[metric] / 5
                acc_p = acc_p + boot.point_runs(z["y"], [z["pred"]])[metric] / 5
            res[("random", cfg, clf)] = (acc_p, acc_b)
            for prot in TARGETS:
                zs = [load("concat", prot, cfg, clf, r) for r in C.RUNS]
                W, _ = boot.weights(zs[0]["y"])
                res[(prot, cfg, clf)] = (boot.point_runs(zs[0]["y"], [z["pred"] for z in zs])[metric],
                                         boot.boot_runs(zs[0]["y"], [z["pred"] for z in zs], W)[metric])
    return res


def rho_tau(a, b):
    return spearmanr(a, b).statistic, kendalltau(a, b).statistic


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A = boot_arrays("macro_f1")
    B = len(next(iter(A.values()))[1])
    rows, topk, over = [], [], []
    for tgt in TARGETS:
        # per classifier
        for clf in list(C.CLASSIFIERS) + ["best_cell"]:
            if clf == "best_cell":
                pr = np.array([max(A[("random", c, k)][0] for k in C.CLASSIFIERS) for c in CFGS])
                pt = np.array([max(A[(tgt, c, k)][0] for k in C.CLASSIFIERS) for c in CFGS])
                br = np.array([np.max([A[("random", c, k)][1] for k in C.CLASSIFIERS], axis=0) for c in CFGS])
                bt = np.array([np.max([A[(tgt, c, k)][1] for k in C.CLASSIFIERS], axis=0) for c in CFGS])
            else:
                pr = np.array([A[("random", c, clf)][0] for c in CFGS])
                pt = np.array([A[(tgt, c, clf)][0] for c in CFGS])
                br = np.array([A[("random", c, clf)][1] for c in CFGS])
                bt = np.array([A[(tgt, c, clf)][1] for c in CFGS])
            rho, tau = rho_tau(pr, pt)
            rb = np.array([rho_tau(br[:, b], bt[:, b]) for b in range(B)])
            rows.append({"target": tgt, "clf": clf, "spearman_rho": rho, "rho_lo": np.percentile(rb[:, 0], 2.5),
                         "rho_hi": np.percentile(rb[:, 0], 97.5), "kendall_tau": tau,
                         "tau_lo": np.percentile(rb[:, 1], 2.5), "tau_hi": np.percentile(rb[:, 1], 97.5)})
            if clf == "best_cell":
                rr = [CFGS[i] for i in np.argsort(-pr)]
                tt = [CFGS[i] for i in np.argsort(-pt)]
                topk.append({"target": tgt, "random_order": " > ".join(rr), "target_order": " > ".join(tt),
                             "top3_random": ",".join(rr[:3]), "top3_target": ",".join(tt[:3]),
                             "top3_overlap": len(set(rr[:3]) & set(tt[:3])),
                             "top5_overlap": len(set(rr[:5]) & set(tt[:5]))})
        # overstatement (best_cell and per classifier)
        for clf in list(C.CLASSIFIERS) + ["best_cell"]:
            def val(prot, cfg, which):
                if clf == "best_cell":
                    return (max(A[(prot, cfg, k)][0] for k in C.CLASSIFIERS) if which == 0
                            else np.max([A[(prot, cfg, k)][1] for k in C.CLASSIFIERS], axis=0))
                return A[(prot, cfg, clf)][which]
            for g, (a, b) in GROUPS_ADDED.items():
                gr = val("random", a, 0) - val("random", b, 0)
                gt = val(tgt, a, 0) - val(tgt, b, 0)
                ob = (val("random", a, 1) - val("random", b, 1)) - (val(tgt, a, 1) - val(tgt, b, 1))
                over.append({"target": tgt, "clf": clf, "group": g, "kind": "gain over Text",
                             "random_value": gr, "target_value": gt, "overstatement": gr - gt,
                             "lo": np.percentile(ob, 2.5), "hi": np.percentile(ob, 97.5)})
            for g, c in GROUPS_ALONE.items():
                gr, gt = val("random", c, 0), val(tgt, c, 0)
                ob = val("random", c, 1) - val(tgt, c, 1)
                over.append({"target": tgt, "clf": clf, "group": g, "kind": "standalone value",
                             "random_value": gr, "target_value": gt, "overstatement": gr - gt,
                             "lo": np.percentile(ob, 2.5), "hi": np.percentile(ob, 97.5)})
    pd.DataFrame(rows).to_csv(OUT / "rank_transfer.csv", index=False)
    pd.DataFrame(topk).to_csv(OUT / "topk.csv", index=False)
    ov = pd.DataFrame(over)
    ov.to_csv(OUT / "overstatement.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())
    print(pd.DataFrame(topk).to_string())
    print(ov[(ov.clf == "best_cell") & (ov.target == "chrono")].round(4).to_string())


if __name__ == "__main__":
    main()
