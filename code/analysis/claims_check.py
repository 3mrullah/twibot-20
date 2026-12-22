"""Evaluate claims C1-C8 (and the E7, E8, E10 rules) with the pre-registered criteria of
outputs/prereg/claims_criteria.json (unchanged; its SHA-256 is checked here). Writes outputs/claims_check.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, best_cells, cell_means, metrics_table  # noqa: E402


def prereg_hash_ok():
    lines = (C.PREREG / "prereg_hashes.txt").read_text(encoding="utf-8").splitlines()
    for ln in lines:
        if ln.startswith("frozen"):
            continue
        h, name = ln.split()
        name = name.lstrip("*")
        if name == "claims_criteria.json":
            return hashlib.sha256((C.PREREG / name).read_bytes()).hexdigest() == h
    return False


def label3(holds, weaker):
    return "holds" if holds else ("holds in weaker form" if weaker else "does not hold")


def main():
    assert prereg_hash_ok(), "claims_criteria.json changed since pre-registration"
    cm = cell_means(metrics_table("concat"))
    bc = best_cells(cm).set_index(["protocol", "config"])
    res = {"criteria_file": "outputs/prereg/claims_criteria.json", "criteria_sha256_verified": True, "claims": {}}

    # ---- C1
    def top(prot, k=4):
        s = bc.loc[prot].loc[C.MAIN_CONFIGS].sort_values("macro_f1", ascending=False)
        return s.iloc[:k]
    tr, tc = top("random"), top("chrono")
    s_r, s_c = set(tr.index[:3]), set(tc.index[:3])
    shared = len(s_r & s_c)
    alt = False
    for t, other in ((tr, s_c), (tc, s_r)):
        third, fourth = t.iloc[2], t.iloc[3]
        if third.macro_f1 - fourth.macro_f1 <= third.macro_f1_sd:
            alt_set = set(t.index[:2]) | {t.index[3]}
            if alt_set == other or (t is tc and alt_set == s_r) or (t is tr and alt_set == s_c):
                alt = True
    # secondary: mean over classifiers
    mo_r = bc.loc["random"].loc[C.MAIN_CONFIGS].mean_over_classifiers.sort_values(ascending=False)
    mo_c = bc.loc["chrono"].loc[C.MAIN_CONFIGS].mean_over_classifiers.sort_values(ascending=False)
    res["claims"]["C1"] = {
        "verdict": label3(shared == 3, shared == 2 or alt),
        "top3_random": list(tr.index[:3]), "top3_chrono": list(tc.index[:3]), "shared": shared,
        "fourth_random": tr.index[3], "fourth_chrono": tc.index[3],
        "values_random": tr.macro_f1.round(4).to_dict(), "values_chrono": tc.macro_f1.round(4).to_dict(),
        "sd_random": tr.macro_f1_sd.round(4).to_dict(), "sd_chrono": tc.macro_f1_sd.round(4).to_dict(),
        "substitution_rule_applied": alt,
        "secondary_top3_mean_over_classifiers": {"random": list(mo_r.index[:3]), "chrono": list(mo_c.index[:3])}}

    # ---- C2
    def drop(cfg, col="macro_f1"):
        return bc.loc[("random", cfg)][col] - bc.loc[("chrono", cfg)][col]
    det = {}
    ok = 0
    for cfg in ("F3", "F4", "F6"):
        a = drop(cfg) > drop("F1")
        b = drop(cfg, "human_recall") > drop(cfg, "bot_recall")
        det[cfg] = {"drop_macro_f1": drop(cfg), "drop_macro_f1_F1": drop("F1"), "a": bool(a),
                    "drop_human_recall": drop(cfg, "human_recall"), "drop_bot_recall": drop(cfg, "bot_recall"),
                    "b": bool(b), "clf_random": bc.loc[("random", cfg)].clf, "clf_chrono": bc.loc[("chrono", cfg)].clf}
        ok += int(a and b)
    res["claims"]["C2"] = {"verdict": label3(ok == 3, ok == 2), "n_configs_satisfying": ok, "details": det}

    # ---- C3
    r5, r3 = bc.loc[("random", "F5")], bc.loc[("random", "F3")]
    c5 = bc.loc[("chrono", "F5")]
    a = r5.macro_f1 >= r3.macro_f1 - 0.02
    cov_r, cov_c = r5.human_recall, c5.human_recall
    b = (cov_c < 0.5 * cov_r) and (c5.human_precision >= 0.90)
    res["claims"]["C3"] = {"verdict": label3(a and b, a != b), "a": bool(a), "b": bool(b),
                           "random_F5_macro_f1": r5.macro_f1, "random_F3_macro_f1": r3.macro_f1,
                           "coverage_random": cov_r, "coverage_chrono": cov_c,
                           "chrono_human_precision_F5": c5.human_precision,
                           "clf_random": r5.clf, "clf_chrono": c5.clf}

    # ---- C4
    br = [bc.loc[("random", c)].macro_f1 for c in C.MAIN_CONFIGS]
    bch = [bc.loc[("chrono", c)].macro_f1 for c in C.MAIN_CONFIGS]
    rho = spearmanr(br, bch).statistic
    per_clf = {}
    for clf in C.CLASSIFIERS:
        x = cm[(cm.protocol == "random") & (cm.clf == clf)].set_index("config").loc[C.MAIN_CONFIGS].macro_f1
        y = cm[(cm.protocol == "chrono") & (cm.clf == clf)].set_index("config").loc[C.MAIN_CONFIGS].macro_f1
        per_clf[clf] = spearmanr(x, y).statistic
    res["claims"]["C4"] = {"verdict": label3(0.20 <= rho <= 0.70, (0.70 < rho <= 0.85) or (0.0 <= rho < 0.20)),
                           "spearman_rho_best_cell": rho, "per_classifier_rho": per_clf}

    # ---- C5
    pdl = pd.read_csv(C.OUT / "bootstrap" / "paired_deltas.csv")
    det = {}
    nconsistent = 0
    for comp in ("F8-F1", "F13-F11"):
        s = pdl[(pdl.comparison == comp) & (pdl.protocol == "chrono")].set_index("clf")
        signs = np.sign(s.delta_macro_f1)
        excl = (s.delta_macro_f1_lo > 0) | (s.delta_macro_f1_hi < 0)
        mixed = len(set(signs[signs != 0])) > 1
        all_contain0 = not excl.any()
        npos = int(((s.delta_macro_f1 > 0) & excl).sum())
        nneg = int(((s.delta_macro_f1 < 0) & excl).sum())
        consistent = max(npos, nneg) >= 4
        det[comp] = {"deltas": s.delta_macro_f1.round(4).to_dict(),
                     "ci": {k: [round(s.loc[k, "delta_macro_f1_lo"], 4), round(s.loc[k, "delta_macro_f1_hi"], 4)] for k in s.index},
                     "mixed_signs": bool(mixed), "every_interval_contains_0": bool(all_contain0),
                     "no_effect_condition": bool(mixed or all_contain0),
                     "same_sign_excluding_0": max(npos, nneg)}
        nconsistent += int(consistent)
    noeff = sum(det[c]["no_effect_condition"] for c in det)
    if noeff == 2:
        v5 = "holds"
    elif noeff == 1:
        v5 = "holds in weaker form"
    elif nconsistent == 2:
        v5 = "does not hold"
    else:
        v5 = "not covered by the pre-registered criteria (gap case: no comparison shows the no-effect pattern, fewer than two show a consistent effect)"
    res["claims"]["C5"] = {"verdict": v5, "details": det,
                           "note": "criteria: holds if both comparisons satisfy the no-effect condition; weaker if exactly one; "
                                   "does not hold if both have >=4 same-sign deltas with intervals excluding 0"}

    # ---- C6
    f = [bc.loc[(f"rolling_{k}", "F13")].macro_f1 for k in (1, 2, 3, 4)]
    strict = max(f[2], f[3]) < min(f[0], f[1])
    weak = np.mean(f[2:]) < np.mean(f[:2])
    res["claims"]["C6"] = {"verdict": label3(strict, weak), "fold_best_macro_f1": f,
                           "fold_best_clf": [bc.loc[(f"rolling_{k}", "F13")].clf for k in (1, 2, 3, 4)]}

    # ---- C7
    pm = pd.read_csv(C.OUT / "audits" / "prevalence_matched.csv")
    det, n = {}, 0
    for clf in C.CLASSIFIERS:
        rr = cm[(cm.protocol == "random") & (cm.config == "F13") & (cm.clf == clf)].iloc[0]
        ch = cm[(cm.protocol == "chrono") & (cm.config == "F13") & (cm.clf == clf)].iloc[0]
        mt = pm[(pm.clf == clf) & (pm.evaluation == "matched")].iloc[0]
        a = ch.human_recall <= rr.human_recall - 0.10
        b = mt.macro_f1 <= rr.macro_f1 - 0.05
        det[clf] = {"random_human_recall": rr.human_recall, "chrono_human_recall": ch.human_recall, "a": bool(a),
                    "random_macro_f1": rr.macro_f1, "matched_macro_f1": mt.macro_f1, "b": bool(b)}
        n += int(a and b)
    res["claims"]["C7"] = {"verdict": label3(n == 5, n in (3, 4)), "n_classifiers": n, "details": det}

    # ---- C8
    ov = pd.read_csv(C.OUT / "audits" / "overlap_sensitivity_chrono.csv")
    s = ov[ov.config == "F13"].set_index("clf")
    n = int((s.diff_without_minus_all <= 0.01).sum())
    res["claims"]["C8"] = {"verdict": label3(n == 5, n in (3, 4)), "n_classifiers": n,
                           "diff_without_overlap_minus_all": s.diff_without_minus_all.round(4).to_dict()}

    # ---- E7
    try:
        cd = pdl[(pdl.comparison == "mp:F9-F1") & (pdl.protocol == "chrono")].set_index("clf")
        cc = pdl[(pdl.comparison == "F9-F1") & (pdl.protocol == "chrono")].set_index("clf")
        npos = int((cd.delta_macro_f1 > 0).sum())
        nexcl = int(((cd.delta_macro_f1_lo > 0) | (cd.delta_macro_f1_hi < 0)).sum())
        persists = npos >= 4 and nexcl >= 3
        shrinks = persists and (cd.delta_macro_f1.median() < 0.5 * cc.delta_macro_f1.median())
        res["E7_meanpool_fusion"] = {"verdict": "shrinks" if shrinks else ("persists" if persists else "vanishes"),
                                     "meanpool_F9-F1_chrono": cd.delta_macro_f1.round(4).to_dict(),
                                     "meanpool_ci": {k: [round(cd.loc[k, "delta_macro_f1_lo"], 4), round(cd.loc[k, "delta_macro_f1_hi"], 4)] for k in cd.index},
                                     "concat_F9-F1_chrono": cc.delta_macro_f1.round(4).to_dict(),
                                     "n_positive": npos, "n_ci_excluding_0": nexcl,
                                     "median_meanpool": cd.delta_macro_f1.median(), "median_concat": cc.delta_macro_f1.median()}
    except Exception as e:  # noqa: BLE001
        res["E7_meanpool_fusion"] = {"error": str(e)}

    # ---- E8
    try:
        ag = best_cells(cell_means(metrics_table("age"))).set_index(["protocol", "config"])
        def dropx(cfg, col="macro_f1"):
            return ag.loc[("random", cfg)][col] - ag.loc[("chrono", cfg)][col]
        a = dropx("F15") > drop("F1")
        b = dropx("F15", "human_recall") > dropx("F15", "bot_recall")
        f3ok = res["claims"]["C2"]["details"]["F3"]["a"] and res["claims"]["C2"]["details"]["F3"]["b"]
        res["E8_age_ablation"] = {"F15_satisfies_C2_a": bool(a), "F15_satisfies_C2_b": bool(b),
                                  "F3_satisfies_C2": bool(f3ok),
                                  "C2_reopened": bool(f3ok and not (a and b)),
                                  "F15_drop_macro_f1": dropx("F15"), "F15_drop_human_recall": dropx("F15", "human_recall"),
                                  "F15_drop_bot_recall": dropx("F15", "bot_recall"),
                                  "F14_random": ag.loc[("random", "F14")].macro_f1, "F14_chrono": ag.loc[("chrono", "F14")].macro_f1,
                                  "F15_random": ag.loc[("random", "F15")].macro_f1, "F15_chrono": ag.loc[("chrono", "F15")].macro_f1,
                                  "F16_random": ag.loc[("random", "F16")].macro_f1, "F16_chrono": ag.loc[("chrono", "F16")].macro_f1}
    except Exception as e:  # noqa: BLE001
        res["E8_age_ablation"] = {"error": str(e)}

    # ---- E10
    try:
        res["E10_selection_regret"] = json.loads((C.OUT / "selection_regret" / "verdict.json").read_text())
    except Exception as e:  # noqa: BLE001
        res["E10_selection_regret"] = {"error": str(e)}

    (C.OUT / "claims_check.json").write_text(json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                            encoding="utf-8")
    for k, v in res["claims"].items():
        print(k, v["verdict"])
    for k in ("E7_meanpool_fusion", "E8_age_ablation", "E10_selection_regret"):
        print(k, {kk: vv for kk, vv in res[k].items() if kk in ("verdict", "C2_reopened", "benefit_claimed", "error")})


if __name__ == "__main__":
    main()
