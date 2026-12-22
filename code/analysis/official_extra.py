"""Post-freeze analyses on the official split (run only after official.py evaluate_test).

  E11 control (labelled control, no claim): official test users split at the pooled chronological
      cutoff (earliest creation time of the pooled chronological test set); Macro-F1, human recall and
      balanced accuracy with user-level bootstrap intervals (B=1000) for the headline (1,183) cell and
      the Yang-style baseline (1,183).
  Overlap audit official train vs test (exact text, ws_lower) and excluded-user sensitivity for the
      dev-selected primary cell (1,173 tweet-bearing test users).
  Paired delta headline - baseline on the 1,183 users (shared indices, B=2000), descriptive.
Outputs: outputs/official_cohort/e11_control.csv, outputs/official/overlap_audit_official.json,
         outputs/official/overlap_sensitivity_official.csv, outputs/official/paired_headline_vs_baseline.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import data_io  # noqa: E402
import boot  # noqa: E402

OFF = C.OUT / "official"


def main():
    if not data_io.selection_frozen():
        raise data_io.GuardError("selection not frozen")
    users = pd.read_parquet(C.CACHE / "users.parquet")
    lab = data_io.official_test_labels(users)
    sel = json.loads(data_io.SELECTION.read_text(encoding="utf-8"))
    created = users.set_index("ID").created_at
    cut = pd.Timestamp(json.load(open(C.CACHE / "splits" / "all" / "_summary.json"))["chrono"]["test"]["created_min"])

    def load_cell(c, parts):
        P, I = [], None
        for run in C.RUNS:
            z = np.load(OFF / "test_preds" / f"{c['rep']}__{c['config']}__{c['clf']}__run{run}.npz")
            P.append(np.concatenate([z[f"{p}__pred"] for p in parts]))
            I = np.concatenate([z[f"{p}__ids"] for p in parts])
        return list(I), P

    p, fb, bl = sel["primary"], sel["fallback_for_tweetless"], sel["baseline"]
    I1, P1 = load_cell(p, ["test"])
    I2, P2 = load_cell(fb, ["test_tweetless"])
    head_I = I1 + I2
    head_P = [np.concatenate([a, b]) for a, b in zip(P1, P2)]
    bl_I, bl_P = load_cell(bl, ["test", "test_tweetless"])
    assert head_I == bl_I
    y = np.array([lab[i] for i in head_I])
    newer = np.array([created[i] >= cut for i in head_I])
    # ---- E11
    rows = []
    for name, P in (("headline (dev-selected + fallback)", head_P), ("Yang-style baseline", bl_P)):
        for grp, m in (("newer (created >= pooled chrono cutoff)", newer), ("older", ~newer), ("all", np.ones_like(newer))):
            yy = y[m]
            W, rd = boot.weights(yy)
            bs = boot.boot_runs(yy, [q[m] for q in P], W)
            pt = boot.point_runs(yy, [q[m] for q in P])
            r = {"model": name, "group": grp, "n": int(m.sum()), "bots": int(yy.sum()), "humans": int((yy == 0).sum()),
                 "cutoff": str(cut)}
            for k in ("macro_f1", "human_recall", "balanced_accuracy", "bot_recall"):
                r[k] = pt[k]
                r[k + "_lo"], r[k + "_hi"] = boot.ci(bs[k])
            rows.append(r)
    d = C.OUT / "official_cohort"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "e11_control.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string())
    # ---- paired headline - baseline (1,183, B=2000)
    W, _ = boot.weights(y, B=C.BOOT_B_TABLE12)
    bh, bb = boot.boot_runs(y, head_P, W), boot.boot_runs(y, bl_P, W)
    ph, pb = boot.point_runs(y, head_P), boot.point_runs(y, bl_P)
    pr = []
    for k in ("accuracy", "macro_f1", "bot_f1", "mcc", "human_recall", "balanced_accuracy"):
        lo, hi = boot.ci(bh[k] - bb[k])
        pr.append({"metric": k, "headline": ph[k], "baseline": pb[k], "delta": ph[k] - pb[k], "lo": lo, "hi": hi})
    pd.DataFrame(pr).to_csv(OFF / "paired_headline_vs_baseline.csv", index=False)
    print(pd.DataFrame(pr).round(4).to_string())
    # ---- overlap audit official train vs test (text only) + sensitivity
    from overlap_audit import audit
    res = audit("official", "official")
    rem = set(res["ws_lower"]["_remaining_ids"])
    (OFF / "overlap_audit_official.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    m = np.array([i in rem for i in I1])
    y1 = np.array([lab[i] for i in I1])
    full = boot.point_runs(y1, P1)
    sub = boot.point_runs(y1[m], [q[m] for q in P1])
    pd.DataFrame([{"cell": f"{p['rep']}__{p['config']}__{p['clf']}", "n_all": len(I1), "n_without_overlap": int(m.sum()),
                   "macro_f1_all": full["macro_f1"], "macro_f1_without_overlap": sub["macro_f1"],
                   "diff": sub["macro_f1"] - full["macro_f1"]}]).to_csv(OFF / "overlap_sensitivity_official.csv", index=False)
    print({k: v for k, v in res["ws_lower"].items() if not k.startswith("_")})


if __name__ == "__main__":
    main()
