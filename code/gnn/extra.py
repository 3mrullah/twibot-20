"""Descriptive extras for the GNN report (not among the interpreted comparisons P1-P8 except as
noted): paired fold-4 minus fold-1 trend differences between models (shared rolling test sets).
Writes outputs/gnn/rolling_trend_paired.csv."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402

S1, _ = A.side("rolling_1")
S4, _ = A.side("rolling_4")
rows = []
for a, b in [("RGCN", "F13_XGB"), ("NOGRAPH", "F13_XGB"), ("RGCN", "NOGRAPH"), ("RGCN", "F13_XGB_meanpool"),
             ("RGCN", "YANG_latestcreated")]:
    for k in ("macro_f1", "human_recall", "bot_recall"):
        ta = S4[a][1][k] - S1[a][1][k]
        tb = S4[b][1][k] - S1[b][1][k]
        d = ta - tb
        rows.append({"a": a, "b": b, "metric": k, "trend_a": S4[a][0][k] - S1[a][0][k],
                     "trend_b": S4[b][0][k] - S1[b][0][k],
                     "trend_a_minus_b": (S4[a][0][k] - S1[a][0][k]) - (S4[b][0][k] - S1[b][0][k]),
                     "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))})
df = pd.DataFrame(rows)
df.to_csv(A.OUT / "rolling_trend_paired.csv", index=False)
print(df.round(4).to_string())
