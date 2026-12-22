"""E10 validation splits (pre-registered in outputs/prereg/claims_criteria.json, E10_selection_regret).

For a base training set (chrono; rolling folds 2, 3, 4 of the pooled 'all' user set):
  scheme a : class-stratified random 1/8 of the base training users (seed 20261130) = validation,
             the other 7/8 = fit set
  scheme b : the newest 1/8 of the base training users by creation date = validation,
             the older 7/8 = fit set (stable sort by (created_at, canonical order); a creation-time
             tie crossing the boundary is moved entirely into the fit set, reported)
n_fit = floor(7 N / 8), n_val = N - n_fit for both schemes.
Base sets with identical training users (rolling_3 == chrono) share their validation split files.
Writes outputs/cache/splits/all/e10_<base>_<a|b>.json with keys train (= fit set) and test (= validation).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from splits import _boundary_with_ties, load_split  # noqa: E402

SEED = 20261130


def main():
    u = pd.read_parquet(C.CACHE / "users.parquet").set_index("ID")
    out_dir = C.CACHE / "splits" / "all"
    summary = {}
    bases = ["chrono", "rolling_2", "rolling_3", "rolling_4"]
    seen = {}
    for base in bases:
        tr = load_split("all", base)["train"]
        key = tuple(sorted(tr))
        if key in seen:
            summary[base] = {"identical_training_set_to": seen[key]}
            continue
        seen[key] = base
        sub = u.loc[tr].copy()
        sub["ID"] = sub.index
        sub = sub.sort_values("uidx")
        ids = sub.ID.to_numpy()
        y = sub.label.to_numpy()
        N = len(ids)
        n_fit = int(np.floor(7 * N / 8))
        n_val = N - n_fit
        # scheme a
        idx = np.arange(N)
        f_a, v_a = train_test_split(idx, test_size=n_val, stratify=y, random_state=SEED)
        # scheme b
        order = np.lexsort((sub.uidx.values, sub.created_at.values))
        cs = sub.created_at.values[order]
        b, moved = _boundary_with_ties(cs, n_fit)
        f_b, v_b = order[:b], order[b:]
        for sch, (f, v, mv) in {"a": (np.sort(f_a), np.sort(v_a), 0), "b": (f_b, v_b, moved)}.items():
            d = {"train": ids[f].tolist(), "test": ids[v].tolist(), "tie_moved": int(mv), "base": base}
            with open(out_dir / f"e10_{base}_{sch}.json", "w", encoding="utf-8") as fh:
                json.dump(d, fh)
            fy, vy = u.loc[d["train"], "label"], u.loc[d["test"], "label"]
            summary[f"{base}_{sch}"] = {
                "fit_n": len(d["train"]), "fit_bots": int(fy.sum()), "fit_humans": int((fy == 0).sum()),
                "val_n": len(d["test"]), "val_bots": int(vy.sum()), "val_humans": int((vy == 0).sum()),
                "val_created_min": str(u.loc[d["test"], "created_at"].min()),
                "val_created_max": str(u.loc[d["test"], "created_at"].max()),
                "fit_created_max": str(u.loc[d["train"], "created_at"].max()),
                "tie_moved": int(mv)}
    (C.OUT / "selection_regret").mkdir(parents=True, exist_ok=True)
    with open(C.OUT / "selection_regret" / "e10_split_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
