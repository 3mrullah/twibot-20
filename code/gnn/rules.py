"""Evaluate EVERY decision rule and interpreted comparison of the frozen graph-reference design
(outputs/gnn/design_frozen.json) from existing analysis files, per protocol.

  .env\\python.exe code\\gnn\\rules.py            -> outputs/gnn_rules/rules_200epoch.json, *_readable.txt,
                                                   extra_200epoch.csv (no refit, no new label access)

The same evaluator is used by code/gnn/analyze_longcap.py for the longer-training models (name map).
Only existing prediction files and existing official-test result files are read; the extra pooled
quantities (drop differences against the mean-pooled F13 XGBoost and the Yang-style 2022-01-01 variant)
are recomputed from existing predictions with the same bootstrap (code/analysis/boot.py).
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

DESIGN = C.OUT / "gnn" / "design_frozen.json"
RO = C.OUT / "gnn_rules"
THR = 0.03
PROTS = ["random", "chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4", "official"]


def _row(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    r = df[m]
    assert len(r) == 1, (kw, len(r))
    return r.iloc[0]


def evaluate(S, P, D, OS, OP, name=None, label="200-epoch"):
    """S summary_pooled, P paired_pooled, D drops, OS official test_summary, OP official test_paired.
    name: map from design model names (RGCN, NOGRAPH, RGCN_NOOWN) to the names used in the files."""
    nm = {"RGCN": "RGCN", "NOGRAPH": "NOGRAPH", "RGCN_NOOWN": "RGCN_NOOWN", "DEGNULL_XGB": "DEGNULL_XGB",
          "DEG_XGB": "DEG_XGB", **(name or {})}

    def summ(model, prot, k="macro_f1"):
        r = _row(OS, model=nm.get(model, model)) if prot == "official" else _row(S, model=nm.get(model, model), protocol=prot)
        return {"value": float(r[k]), "lo": float(r[k + "_lo"]), "hi": float(r[k + "_hi"])}

    def pair(a, b, prot, k="macro_f1"):
        a_, b_ = nm.get(a, a), nm.get(b, b)
        if prot == "official":
            r = _row(OP, a=a_, b=b_, metric=k)
        else:
            r = _row(P, a=a_, b=b_, protocol=prot, metric=k)
        return {"diff": float(r["diff"]), "lo": float(r.lo), "hi": float(r.hi)}

    def drop(model, k, tgt="chrono"):
        r = _row(D, model=nm.get(model, model), target=tgt, metric=k)
        out = {"drop": float(r["drop"]), "lo": float(r.lo), "hi": float(r.hi)}
        for ref in ("F13_XGB",):
            out[f"minus_{ref}"] = {"diff": float(r[f"drop_minus_{ref}"]), "lo": float(r[f"drop_minus_{ref}_lo"]),
                                   "hi": float(r[f"drop_minus_{ref}_hi"])}
        return out

    rules = {}
    # 1-3: graph reference also degrades / robust / inconclusive (defined on the chronological drop)
    dm, dh = drop("RGCN", "macro_f1"), drop("RGCN", "human_recall")
    if dm["lo"] > THR and dh["lo"] > 0:
        v = "graph_reference_also_degrades_chronologically"
    elif dm["hi"] < THR:
        v = "graph_reference_is_robust"
    else:
        v = "inconclusive"
    rules["degrades_robust_inconclusive"] = {
        "rule": {"graph_reference_also_degrades_chronologically": "lower 95% bound of D_RGCN > 0.03 AND lower bound of the human-recall drop > 0",
                 "graph_reference_is_robust": "upper 95% bound of D_RGCN < 0.03", "inconclusive": "any other outcome"},
        "inputs": {"D_RGCN_macro_f1": dm, "D_RGCN_human_recall": dh, "threshold": THR},
        "outcome": v}
    # descriptive extension to the rolling targets (random -> fold k); not part of the frozen rule
    ext = {}
    for f in (1, 2, 3, 4):
        a, b = drop("RGCN", "macro_f1", f"rolling_{f}"), drop("RGCN", "human_recall", f"rolling_{f}")
        ext[f"rolling_{f}"] = {"D_macro_f1": [a["drop"], a["lo"], a["hi"]], "D_human_recall": [b["drop"], b["lo"], b["hi"]],
                               "would_meet_degrades_rule": bool(a["lo"] > THR and b["lo"] > 0)}
    rules["degrades_robust_inconclusive"]["descriptive_rolling_targets_not_in_rule"] = ext
    # 4: relative to F13 XGB
    mm = dm["minus_F13_XGB"]
    rel = ("degrades less than F13 XGB" if mm["hi"] < 0 else "degrades more than F13 XGB" if mm["lo"] > 0
           else "no resolvable difference")
    rules["relative_to_F13XGB"] = {"rule": "'less' if upper bound of D_RGCN - D_F13XGB < 0; 'more' if lower bound > 0; otherwise 'no resolvable difference'",
                                   "inputs": {"D_RGCN_minus_D_F13XGB": mm}, "outcome": rel}
    # 5-7: per-protocol rules
    beats, helps, nullm = {}, {}, {}
    for p in PROTS:
        x = pair("RGCN", "F13_XGB", p)
        beats[p] = {**x, "outcome": "RGCN better" if x["lo"] > 0 else "RGCN worse" if x["hi"] < 0 else "not met"}
        g = pair("RGCN", "NOGRAPH", p)
        helps[p] = {**g, "outcome": "met" if g["lo"] > 0 else "not met"}
        dn = summ("DEGNULL_XGB", p)
        c = pair("RGCN", "RGCN_NOOWN", p)
        nullm[p] = {"DEGNULL_XGB_macro_f1": dn, "RGCN_minus_RGCN_NOOWN": c,
                    "disjunct_1_degnull_lo_gt_0.5": bool(dn["lo"] > 0.5),
                    "disjunct_2_rgcn_minus_noown_lo_gt_0": bool(c["lo"] > 0),
                    "outcome": "material" if (dn["lo"] > 0.5 or c["lo"] > 0) else "not material",
                    "rgcn_minus_noown_excludes_zero_either_sign": bool(c["lo"] > 0 or c["hi"] < 0)}
    rules["rgcn_beats_F13XGB_on_a_protocol"] = {"rule": "lower bound of RGCN - F13 XGB Macro-F1 > 0 (and 'worse' if upper bound < 0)", "per_protocol": beats,
                                                "met_on": [p for p in PROTS if beats[p]["outcome"] == "RGCN better"],
                                                "worse_on": [p for p in PROTS if beats[p]["outcome"] == "RGCN worse"]}
    rules["graph_helps"] = {"rule": "lower bound of RGCN - NOGRAPH > 0 on that protocol", "per_protocol": helps,
                            "met_on": [p for p in PROTS if helps[p]["outcome"] == "met"]}
    rules["null_artefact_material"] = {"rule": "DEGNULL_XGB Macro-F1 lower bound > 0.5 on a protocol, or RGCN - RGCN_NOOWN lower bound > 0",
                                       "per_protocol": nullm,
                                       "material_on": [p for p in PROTS if nullm[p]["outcome"] == "material"],
                                       "max_abs_rgcn_minus_noown": max(abs(nullm[p]["RGCN_minus_RGCN_NOOWN"]["diff"]) for p in PROTS),
                                       "rgcn_minus_noown_excludes_zero_on": [p for p in PROTS if nullm[p]["rgcn_minus_noown_excludes_zero_either_sign"]]}
    # interpreted comparisons P1-P8 (outcomes as numbers; no further rule)
    comps = {"P1_rgcn_chrono_drop": {"macro_f1": dm, "human_recall": dh, "bot_recall": drop("RGCN", "bot_recall"),
                                     "balanced_accuracy": drop("RGCN", "balanced_accuracy")},
             "P2_drop_vs_F13XGB": mm,
             "P3_graph_contribution": {p: pair("RGCN", "NOGRAPH", p) for p in PROTS},
             "P4_rgcn_vs_F13XGB": {p: {"macro_f1": pair("RGCN", "F13_XGB", p), "human_recall": pair("RGCN", "F13_XGB", p, "human_recall")} for p in PROTS},
             "P5_rgcn_vs_yang": {p: {"YANG_latestcreated": pair("RGCN", "YANG_latestcreated", p),
                                     "YANG_ref2022": pair("RGCN", "YANG_ref2022", p)} for p in PROTS},
             "P6_null_artefact": {"DEGNULL_XGB_chrono_drop": drop("DEGNULL_XGB", "macro_f1"),
                                  "per_protocol": {p: nullm[p] for p in PROTS}}}
    return {"label": label, "rules": rules, "interpreted_comparisons": comps}


def readable(res, sub=None) -> str:
    L = [f"Frozen-design decision rules of the graph reference: outcomes ({res['label']})",
         "Design: outputs/gnn/design_frozen.json (SHA-256 30b2ee60e9f22a569e9263b615dd6deecb89e0665a4a75cd55fe435cd8069f7d,",
         "frozen 2026-12-01T07:16:48Z, before the first fit). Threshold 0.03 Macro-F1. Intervals: 95% user-level bootstrap.",
         "Protocols: random, chrono(logical), rolling folds 1-4, official (1,173 tweet-bearing test accounts).", ""]
    r = res["rules"]
    x = r["degrades_robust_inconclusive"]
    i = x["inputs"]
    L += ["1. graph_reference_also_degrades_chronologically / graph_reference_is_robust / inconclusive",
          f"   Rule: degrades if lower bound of D_RGCN > 0.03 and lower bound of human-recall drop > 0; robust if upper bound < 0.03.",
          f"   Inputs: D_RGCN = {i['D_RGCN_macro_f1']['drop']:.4f} [{i['D_RGCN_macro_f1']['lo']:.4f}, {i['D_RGCN_macro_f1']['hi']:.4f}];"
          f" human-recall drop = {i['D_RGCN_human_recall']['drop']:.4f} [{i['D_RGCN_human_recall']['lo']:.4f}, {i['D_RGCN_human_recall']['hi']:.4f}]",
          f"   Outcome: {x['outcome']}", ""]
    y = r["relative_to_F13XGB"]
    L += ["2. relative_to_F13XGB",
          "   Rule: 'less' if upper bound of D_RGCN - D_F13XGB < 0; 'more' if lower bound > 0; otherwise no resolvable difference.",
          f"   Inputs: D_RGCN - D_F13XGB = {y['inputs']['D_RGCN_minus_D_F13XGB']['diff']:+.4f} [{y['inputs']['D_RGCN_minus_D_F13XGB']['lo']:+.4f}, {y['inputs']['D_RGCN_minus_D_F13XGB']['hi']:+.4f}]",
          f"   Outcome: {y['outcome']}", ""]
    L += ["3. rgcn_beats_F13XGB_on_a_protocol (lower bound of RGCN - F13 XGB > 0; 'worse' if upper bound < 0)"]
    for p, v in r["rgcn_beats_F13XGB_on_a_protocol"]["per_protocol"].items():
        L.append(f"   {p:10s} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] -> {v['outcome']}")
    L += ["", "4. graph_helps (lower bound of RGCN - NOGRAPH > 0)"]
    for p, v in r["graph_helps"]["per_protocol"].items():
        L.append(f"   {p:10s} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] -> {v['outcome']}")
    L += [f"   Met on: {r['graph_helps']['met_on'] or 'no protocol'}", "",
          "5. null_artefact_material (DEGNULL_XGB Macro-F1 lower bound > 0.5 on a protocol, OR RGCN - RGCN_NOOWN lower bound > 0)"]
    for p, v in r["null_artefact_material"]["per_protocol"].items():
        d, c = v["DEGNULL_XGB_macro_f1"], v["RGCN_minus_RGCN_NOOWN"]
        L.append(f"   {p:10s} DEGNULL {d['value']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}] (>0.5: {v['disjunct_1_degnull_lo_gt_0.5']}); "
                 f"RGCN-NOOWN {c['diff']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] (>0: {v['disjunct_2_rgcn_minus_noown_lo_gt_0']}) -> {v['outcome']}")
    L += [f"   Material on: {r['null_artefact_material']['material_on']}",
          f"   Largest |RGCN - NOOWN|: {r['null_artefact_material']['max_abs_rgcn_minus_noown']:.4f}; intervals excluding zero (either sign) on: {r['null_artefact_material']['rgcn_minus_noown_excludes_zero_on']}",
          "", "Interpreted comparisons P5 (RGCN - Yang-style baseline, Macro-F1, paired)"]
    for p, v in res["interpreted_comparisons"]["P5_rgcn_vs_yang"].items():
        a, b = v["YANG_latestcreated"], v["YANG_ref2022"]
        L.append(f"   {p:10s} vs latest creation {a['diff']:+.4f} [{a['lo']:+.4f}, {a['hi']:+.4f}]; vs 2022-01-01 {b['diff']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]")
    if sub is not None:
        L += ["", "Interpreted comparison P7 (test accounts with >= 1 labelled training neighbour vs none; Macro-F1; RGCN - NOGRAPH within subgroup)"]
        for _, s in sub.iterrows():
            L.append(f"   {s.protocol:10s} {s.subgroup:20s} n={s.n_test:8.1f} RGCN {s.RGCN:.4f} NOGRAPH {s.NOGRAPH:.4f} F13_XGB {s.F13_XGB:.4f} "
                     f"RGCN-NOGRAPH {s['diff']:+.4f} [{s.lo:+.4f}, {s.hi:+.4f}]")
    L += ["", "P1-P4, P6 and P8 values: see the JSON file, the graph-reference table of the paper and supplementary files S38-S46."]
    return "\n".join(L) + "\n"


def p7_table(sub_s, sub_p, off_s, off_p, nm=None):
    nm = nm or {}
    rows = []
    for p in PROTS:
        for g in ("ge1_train_neighbour", "no_train_neighbour"):
            if p == "official":
                s, pp = off_s[off_s.subgroup == g], off_p[off_p.subgroup == g]
            else:
                s, pp = sub_s[(sub_s.subgroup == g) & (sub_s.protocol == p)], sub_p[(sub_p.subgroup == g) & (sub_p.protocol == p)]
            v = {m: float(s[s.model == nm.get(m, m)].macro_f1.iloc[0]) for m in ("RGCN", "NOGRAPH", "F13_XGB")}
            hr = {m + "_hr": float(s[s.model == nm.get(m, m)].human_recall.iloc[0]) for m in ("RGCN", "NOGRAPH", "F13_XGB")}
            d = pp[(pp.a == nm.get("RGCN", "RGCN")) & (pp.b == nm.get("NOGRAPH", "NOGRAPH")) & (pp.metric == "macro_f1")].iloc[0]
            rows.append({"protocol": p, "subgroup": g, "n_test": float(s.n_test.iloc[0]), **v, **hr,
                         "diff": float(d["diff"]), "lo": float(d.lo), "hi": float(d.hi)})
    return pd.DataFrame(rows)


def extra_drops(models=("RGCN", "NOGRAPH", "RGCN_NOOWN"), refs=("F13_XGB_meanpool", "YANG_ref2022", "YANG_latestcreated"),
                loader=None, label="200-epoch"):
    """Drop differences (random -> chrono) of the networks against further comparators, recomputed from
    existing predictions with the bootstrap of code/gnn/analyze.py (same weights, same construction)."""
    import analyze as A
    if loader is not None:
        A.load = loader
    mods = list(dict.fromkeys(list(models) + list(refs) + ["F13_XGB"]))
    sr, _ = A.side("random", models=mods)
    sc, _ = A.side("chrono", models=mods)
    rows = []
    for m in models:
        for k in ("macro_f1", "human_recall", "bot_recall", "balanced_accuracy"):
            dm = sr[m][1][k] - sc[m][1][k]
            pm = sr[m][0][k] - sc[m][0][k]
            for ref in refs:
                dr = sr[ref][1][k] - sc[ref][1][k]
                pr = sr[ref][0][k] - sc[ref][0][k]
                lo, hi = A.ci(dm - dr)
                rows.append({"label": label, "model": m, "ref": ref, "metric": k, "drop_model": pm, "drop_ref": pr,
                             "drop_model_minus_ref": pm - pr, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def main():
    RO.mkdir(parents=True, exist_ok=True)
    G = C.OUT / "gnn"
    S = pd.read_csv(G / "summary_pooled.csv")
    P = pd.read_csv(G / "paired_pooled.csv")
    D = pd.read_csv(G / "drops.csv")
    OS = pd.read_csv(G / "official" / "test_summary.csv")
    OP = pd.read_csv(G / "official" / "test_paired.csv")
    res = evaluate(S, P, D, OS, OP)
    sub = p7_table(pd.read_csv(G / "subgroup_summary.csv"), pd.read_csv(G / "subgroup_paired.csv"),
                   pd.read_csv(G / "official" / "test_subgroup_summary.csv"), pd.read_csv(G / "official" / "test_subgroup_paired.csv"))
    sub.to_csv(RO / "p7_subgroups_200epoch.csv", index=False)
    ex = extra_drops()
    ex.to_csv(RO / "extra_drops_200epoch.csv", index=False)
    res["extra_drops"] = ex.to_dict(orient="records")
    res["design_sha256"] = hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    res["written_utc"] = datetime.now(timezone.utc).isoformat()
    res["sources"] = ["outputs/gnn/summary_pooled.csv", "outputs/gnn/paired_pooled.csv", "outputs/gnn/drops.csv",
                      "outputs/gnn/official/test_summary.csv", "outputs/gnn/official/test_paired.csv",
                      "outputs/gnn/subgroup_*.csv", "outputs/gnn/official/test_subgroup_*.csv", "outputs/gnn/preds/*.npz (extra drops)"]
    (RO / "rules_200epoch.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    (RO / "rules_200epoch_readable.txt").write_text(readable(res, sub), encoding="utf-8")
    print(readable(res, sub))
    print(ex[ex.metric == "macro_f1"].round(4).to_string())


if __name__ == "__main__":
    main()
