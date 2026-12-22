"""Round 2, task 4: supporting facts for the rewrite (read-only over existing outputs; writes only
outputs/r2_support/).

  dev_top_cells.csv     top cells per official-split pool from outputs/official/dev_metrics.csv
                        (dev only; official-test labels are not touched)
  dev_top_configs.csv   best dev cell per configuration, primary pool (F1-F13 concat)
  timeline.csv          first/last file modification time (UTC) per output group and log, relative to
                        the pre-registration freeze (outputs/prereg/prereg_hashes.txt)
  prior_share.json      share of the analysis set that was analysed in the previous paper version
                        (train.json accounts)
Nothing under outputs/prereg/ is modified (read only).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

OUT = C.OUT / "r2_support"


def mt(p: Path):
    return datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)


def group_times(name, paths, note=""):
    files = [p for p in paths if p.is_file()]
    if not files:
        return {"group": name, "n_files": 0, "first_mtime_utc": None, "last_mtime_utc": None, "note": note}
    ts = sorted(mt(p) for p in files)
    return {"group": name, "n_files": len(files), "first_mtime_utc": ts[0].isoformat(),
            "last_mtime_utc": ts[-1].isoformat(), "note": note}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # ---------------- dev top cells
    d = pd.read_csv(C.OUT / "official" / "dev_metrics.csv")
    pools = {"primary_concat_F1-F13": (d.rep == "concat") & d.config.isin(C.MAIN_CONFIGS),
             "meanpool": d.rep == "meanpool",
             "text_free": (d.rep == "concat") & d.config.isin(["F2", "F3", "F4", "F5", "F6", "F7", "F12"]),
             "text_only": (d.rep == "concat") & (d.config == "F1"),
             "baseline": d.rep == "profile"}
    rows = []
    for pool, mask in pools.items():
        g = d[mask & (d.dev_set == "dev_2350")].groupby(["rep", "config", "clf"]).agg(
            dev_macro_f1=("macro_f1", "mean"), dev_macro_f1_sd=("macro_f1", "std"), dev_mcc=("mcc", "mean"),
            dev_bacc=("balanced_accuracy", "mean"), dev_human_recall=("human_recall", "mean")).reset_index()
        g = g.sort_values("dev_macro_f1", ascending=False).reset_index(drop=True)
        for i, r in g.head(5).iterrows():
            rows.append({"pool": pool, "rank": i + 1, **r.to_dict()})
    pd.DataFrame(rows).to_csv(OUT / "dev_top_cells.csv", index=False)
    g = d[pools["primary_concat_F1-F13"] & (d.dev_set == "dev_2350")].groupby(["config", "clf"]).macro_f1.mean()
    best = g.groupby("config").agg(["max", "idxmax"]).reset_index()
    best["best_clf"] = best["idxmax"].map(lambda t: t[1])
    best = best.drop(columns="idxmax").rename(columns={"max": "dev_macro_f1_best_cell"})
    best = best.sort_values("dev_macro_f1_best_cell", ascending=False).reset_index(drop=True)
    best["rank"] = best.index + 1
    best.to_csv(OUT / "dev_top_configs.csv", index=False)

    # ---------------- timeline
    prereg_line = [l for l in (C.PREREG / "prereg_hashes.txt").read_text(encoding="utf-8").splitlines()
                   if l.startswith("frozen")][0]
    freeze = datetime.fromisoformat(prereg_line.split()[1].replace("Z", "+00:00"))
    O = C.OUT
    groups = [
        group_times("prereg JSON files (mtime)", list((O / "prereg").glob("*.json"))),
        group_times("prereg_hashes.txt", [O / "prereg" / "prereg_hashes.txt"]),
        group_times("cache: users/profile/ner/embeddings/splits", [p for p in (O / "cache").rglob("*") if p.is_file()]),
        group_times("E1 repro on train.json subset (outputs/repro, excl. leakage json)",
                    [p for p in (O / "repro").rglob("*") if "leakage" not in p.name]),
        group_times("E2/E2b pooled concat grid preds", list((O / "main_grid" / "concat" / "preds").glob("*.npz"))),
        group_times("E2 pooled random+chrono preds", [p for p in (O / "main_grid" / "concat" / "preds").glob("*.npz")
                                                     if p.name.startswith(("random__", "chrono__"))]),
        group_times("E2b rolling preds", [p for p in (O / "main_grid" / "concat" / "preds").glob("rolling_*.npz")]),
        group_times("E6 Yang-style pooled preds", list((O / "baseline_yang2020" / "preds").glob("*.npz"))),
        group_times("E7 mean-pooled grid preds", list((O / "meanpool_grid" / "meanpool" / "preds").glob("*.npz"))),
        group_times("E8 age ablation preds", list((O / "age_ablation" / "concat" / "preds").glob("*.npz"))),
        group_times("E4 official dev preds", list((O / "official" / "dev_preds").glob("*"))),
        group_times("E4 official selection.json", [O / "official" / "selection.json"]),
        group_times("E4 official test preds", list((O / "official" / "test_preds").glob("*"))),
        group_times("E9 transfer audit (round 1 files)", [O / "transfer_audit" / f for f in
                                                          ("overstatement.csv", "rank_transfer.csv", "topk.csv")]),
        group_times("E10 selection regret", [p for p in (O / "selection_regret").rglob("*") if p.is_file()]),
        group_times("E13 bootstrap", [p for p in (O / "bootstrap").rglob("*") if p.is_file()]),
        group_times("E3 audits", [p for p in (O / "audits").rglob("*") if p.is_file()]),
    ]
    for lg in sorted(C.LOGS.glob("*.log")):
        groups.append(group_times(f"log {lg.name}", [lg], note="last write = end of logged job"))
    tl = pd.DataFrame(groups)
    tl["first_minus_freeze_min"] = tl.first_mtime_utc.map(
        lambda s: None if s is None else round((datetime.fromisoformat(s) - freeze).total_seconds() / 60, 1))
    tl["prereg_freeze_utc"] = freeze.isoformat()
    tl.to_csv(OUT / "timeline.csv", index=False)

    # ---------------- share analysed in the previous version
    u = pd.read_parquet(C.CACHE / "users.parquet")
    a = u[~u.tweetless]
    share = {"analysis_set": int(len(a)), "analysis_set_from_train_json": int((a.source == "train").sum()),
             "share_analysis_set_from_train_json": float((a.source == "train").mean()),
             "labelled_total": int(len(u)), "labelled_from_train_json": int((u.source == "train").sum()),
             "share_labelled_from_train_json": float((u.source == "train").mean()),
             "note": "the previous paper version (r1) analysed train.json only; these accounts are part of every "
                     "pooled protocol in round 1 and round 2"}
    (OUT / "prior_share.json").write_text(json.dumps(share, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).round(4).to_string())
    print(best.round(4).to_string())
    print(tl[["group", "n_files", "first_mtime_utc", "last_mtime_utc", "first_minus_freeze_min"]].to_string())
    print(share)


if __name__ == "__main__":
    main()
