"""Supporting facts for the final revision pass (read-only over existing outputs; writes only
outputs/r3_support/).

  f15_within_classifier.csv   F15 (Metadata without account age): random -> chronological Macro-F1, human-recall
                              and bot-recall drops per classifier (same classifier on both sides; five-run means
                              from outputs/age_ablation/cell_means_age.csv), next to the best-cell C2 check
  f3_within_classifier.csv    the same for F3 (Metadata), for comparison
  subgraph_label_mixing.json  label mixing of the undirected pairs of the analysis-set subgraph (11,746 accounts;
                              outputs/gnn/cache/edges.csv) next to the all-labelled count of the edge probe
  timeline.csv                first/last modification time (UTC) per output group: the groups of
                              outputs/r2_support/timeline.csv plus every later dated experiment (follow-subgraph
                              probe, rate-only baseline variants, graph reference, its longer-training run, the
                              decision-rule evaluation), relative to the pre-specification freeze
  digests.json                SHA-256 of the official-split selection file, the graph design and its addendum
Nothing under outputs/prereg/ is modified.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

OUT = C.OUT / "r3_support"


def mt(p: Path):
    return datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)


def group_times(name, paths, note=""):
    files = [p for p in paths if p.is_file()]
    if not files:
        return {"group": name, "n_files": 0, "first_mtime_utc": None, "last_mtime_utc": None, "note": note}
    ts = sorted(mt(p) for p in files)
    return {"group": name, "n_files": len(files), "first_mtime_utc": ts[0].isoformat(),
            "last_mtime_utc": ts[-1].isoformat(), "note": note}


def within(cfg, df, name):
    rows = []
    for clf in C.CLASSIFIERS:
        a = df[(df.protocol == "random") & (df.config == cfg) & (df.clf == clf)].iloc[0]
        b = df[(df.protocol == "chrono") & (df.config == cfg) & (df.clf == clf)].iloc[0]
        rows.append({"config": cfg, "clf": clf, "random_macro_f1": a.macro_f1, "chrono_macro_f1": b.macro_f1,
                     "drop_macro_f1": a.macro_f1 - b.macro_f1,
                     "drop_human_recall": a.human_recall - b.human_recall, "drop_bot_recall": a.bot_recall - b.bot_recall,
                     "human_drop_exceeds_bot_drop": bool(a.human_recall - b.human_recall > a.bot_recall - b.bot_recall),
                     "source": name})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    O = C.OUT
    # ---------------- F15 / F3 within-classifier drops
    age = pd.read_csv(O / "age_ablation" / "cell_means_age.csv")
    cm = pd.read_csv(O / "main_grid" / "cell_means_concat.csv")
    f15 = within("F15", age, "outputs/age_ablation/cell_means_age.csv")
    f3 = within("F3", cm, "outputs/main_grid/cell_means_concat.csv")
    txt = within("F1", cm, "outputs/main_grid/cell_means_concat.csv")
    f15.to_csv(OUT / "f15_within_classifier.csv", index=False)
    f3.to_csv(OUT / "f3_within_classifier.csv", index=False)
    txt.to_csv(OUT / "f1_within_classifier.csv", index=False)
    summ = {"F15": {"drop_macro_f1_min": float(f15.drop_macro_f1.min()),
                    "drop_macro_f1_max": float(f15.drop_macro_f1.max()),
                    "drop_human_recall_min": float(f15.drop_human_recall.min()),
                    "drop_human_recall_max": float(f15.drop_human_recall.max()),
                    "drop_bot_recall_min": float(f15.drop_bot_recall.min()),
                    "drop_bot_recall_max": float(f15.drop_bot_recall.max()),
                    "every_classifier_human_drop_exceeds_bot_drop": bool(f15.human_drop_exceeds_bot_drop.all()),
                    "every_classifier_drop_exceeds_text_drop_same_classifier": bool(
                        (f15.set_index("clf").drop_macro_f1 > txt.set_index("clf").drop_macro_f1).all())},
            "F1_text_drop_macro_f1_min": float(txt.drop_macro_f1.min()), "F1_text_drop_macro_f1_max": float(txt.drop_macro_f1.max())}
    (OUT / "f15_within_classifier_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")

    # ---------------- label mixing in the analysis-set subgraph
    u = pd.read_parquet(C.CACHE / "users.parquet").set_index("ID")
    e = pd.read_csv(O / "gnn" / "cache" / "edges.csv", dtype={"src": str, "dst": str})
    pairs = {tuple(sorted(p)) for p in zip(e.src, e.dst)}
    lab = u.label.to_dict()
    mix = {"human-human": 0, "bot-human": 0, "bot-bot": 0}
    for a, b in pairs:
        s = lab[a] + lab[b]
        mix[["human-human", "bot-human", "bot-bot"][int(s)]] += 1
    probe = json.loads((O / "graph_probe" / "probe_summary.json").read_text(encoding="utf-8"))["labelled_edges"]
    res = {"analysis_set_undirected_pairs": len(pairs), "analysis_set_label_mixing": mix,
           "analysis_set_bot_human_share": mix["bot-human"] / len(pairs),
           "all_labelled_undirected_pairs": probe["undirected_pairs"],
           "all_labelled_label_mixing": probe["label_mixing_undirected"],
           "all_labelled_bot_human_share": probe["label_mixing_undirected"]["bot-human"] / probe["undirected_pairs"],
           "difference_pairs": probe["undirected_pairs"] - len(pairs),
           "note": "the pairs counted among all 11,826 labelled accounts but not in the analysis set touch at least one "
                   "of the 80 accounts without tweets (the analysis set excludes them)"}
    (OUT / "subgraph_label_mixing.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # ---------------- timeline (all dated experiments)
    prereg_line = [l for l in (C.PREREG / "prereg_hashes.txt").read_text(encoding="utf-8").splitlines()
                   if l.startswith("frozen")][0]
    freeze = datetime.fromisoformat(prereg_line.split()[1].replace("Z", "+00:00"))
    old = pd.read_csv(O / "r2_support" / "timeline.csv")
    old = old[~old.group.str.startswith("log ")].copy()
    old["group"] = old.group.str.replace("E9 transfer audit (round 1 files)", "E9 transfer audit (first files)", regex=False)
    new = [
        group_times("Per-classifier overstatement and recall drops (outputs/transfer_audit/r2_*)",
                    list((O / "transfer_audit").glob("r2_*"))),
        group_times("Yang-style rate-only variants (outputs/baseline_yang2020/r2_*)", list((O / "baseline_yang2020").glob("r2_*"))),
        group_times("Official dev top cells (outputs/r2_support/dev_top_*)", list((O / "r2_support").glob("dev_top_*"))),
        group_times("Follow-subgraph probe (outputs/graph_probe)", [p for p in (O / "graph_probe").rglob("*") if p.is_file()]),
        group_times("Graph reference: frozen design (design_frozen.json, design_hash.txt)",
                    [O / "gnn" / "design_frozen.json", O / "gnn" / "design_hash.txt"]),
        group_times("Graph reference: edge cache", list((O / "gnn" / "cache").glob("*"))),
        group_times("Graph reference: pooled predictions (200-epoch cap)", list((O / "gnn" / "preds").glob("*.npz"))),
        group_times("Graph reference: official predictions (200-epoch cap)", list((O / "gnn" / "official" / "preds").glob("*.npz"))),
        group_times("Graph reference: official freeze file", [O / "gnn" / "official" / "official_freeze.json"]),
        group_times("Graph reference: official-test label access log", [O / "gnn" / "official" / "test_label_access.log"],
                    note="one line, written at the single access"),
        group_times("Graph reference: analysis files (200-epoch cap)", [p for p in (O / "gnn").glob("*.csv")] + [O / "gnn" / "decisions_pooled.json"]),
        group_times("Graph reference: decision-rule evaluation (outputs/gnn_rules)", [p for p in (O / "gnn_rules").glob("*") if p.is_file()]),
        group_times("Longer-training run: design addendum (design_addendum.json, hash)",
                    [O / "gnn_longcap" / "design_addendum.json", O / "gnn_longcap" / "design_addendum_hash.txt"]),
        group_times("Longer-training run: pooled predictions (cap 1000)", list((O / "gnn_longcap" / "preds").glob("*.npz"))),
        group_times("Longer-training run: official predictions (cap 1000)", list((O / "gnn_longcap" / "official" / "preds").glob("*.npz"))),
        group_times("Longer-training run: official freeze file", [O / "gnn_longcap" / "official" / "official_freeze.json"]),
        group_times("Longer-training run: official-test label access log", [O / "gnn_longcap" / "official" / "test_label_access.log"],
                    note="one line, written at the single further access"),
        group_times("Longer-training run: analysis files", [p for p in (O / "gnn_longcap").glob("*.csv")] + list((O / "gnn_longcap" / "official").glob("*.csv"))),
    ]
    nt = pd.DataFrame(new)
    nt["first_minus_freeze_min"] = nt.first_mtime_utc.map(
        lambda s: None if not isinstance(s, str) else round((datetime.fromisoformat(s) - freeze).total_seconds() / 60, 1))
    nt["prereg_freeze_utc"] = freeze.isoformat()
    tl = pd.concat([old, nt], ignore_index=True)
    tl.to_csv(OUT / "timeline.csv", index=False)

    # ---------------- digests
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    dg = {"official_selection_json": {"file": "outputs/official/selection.json (supplementary S20_prespecification_official_selection_frozen.json)",
                                      "sha256": sha(O / "official" / "selection.json"),
                                      "recorded_in": "outputs/official/selection.sha256",
                                      "recorded_value": (O / "official" / "selection.sha256").read_text(encoding="utf-8").split()[0],
                                      "mtime_utc": mt(O / "official" / "selection.json").isoformat()},
          "graph_design": {"sha256": sha(O / "gnn" / "design_frozen.json"),
                           "recorded_value": (O / "gnn" / "design_hash.txt").read_text(encoding="utf-8").split()[0]},
          "graph_design_addendum": {"sha256": sha(O / "gnn_longcap" / "design_addendum.json"),
                                    "recorded_value": (O / "gnn_longcap" / "design_addendum_hash.txt").read_text(encoding="utf-8").split()[0]}}
    for k, v in dg.items():
        assert v["sha256"] == v["recorded_value"], k
    (OUT / "digests.json").write_text(json.dumps(dg, indent=2), encoding="utf-8")
    print(f15.round(4).to_string())
    print(json.dumps(summ, indent=1))
    print(json.dumps(res, indent=1))
    print(tl[["group", "n_files", "first_mtime_utc", "last_mtime_utc"]].tail(len(new)).to_string())
    print(json.dumps(dg, indent=1))


if __name__ == "__main__":
    main()
