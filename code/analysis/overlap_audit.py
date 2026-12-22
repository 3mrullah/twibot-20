"""Exact-text overlap audit between the training and test users of a split.

For each text normalisation variant ('stripped' = tweet.strip(); 'ws_lower' = whitespace runs
collapsed to one space and lower-cased, the variant that reproduces the previous audit, see
outputs/repro/):
  n_unique_test_texts, n_shared (unique test texts that also occur in training users' tweets),
  share, n_shared_retweets (shared texts starting with 'RT @'), affected test users,
  remaining test users (and their class counts).
Usage: .env\\python.exe code\\analysis\\overlap_audit.py --users train_subset --protocol chrono --out outputs/repro/overlap_audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from splits import load_split  # noqa: E402


def audit(userset: str, protocol: str) -> dict:
    sp = load_split(userset, protocol)
    tw = pd.read_parquet(C.CACHE / "tweets.parquet", columns=["ID", "text"])
    tw["ws_lower"] = tw["text"].map(lambda t: " ".join(t.split()).lower())
    users = pd.read_parquet(C.CACHE / "users.parquet", columns=["ID", "label"]).set_index("ID")
    tr, te = set(sp["train"]), set(sp["test"])
    out = {"userset": userset, "protocol": protocol, "n_train": len(tr), "n_test": len(te)}
    for var in ("stripped", "ws_lower"):
        col = "text" if var == "stripped" else "ws_lower"
        a = tw[tw.ID.isin(tr)][col]
        b = tw[tw.ID.isin(te)][["ID", col]]
        train_texts = set(a)
        test_unique = set(b[col])
        shared = test_unique & train_texts
        rt = sum(1 for t in shared if t.lstrip().lower().startswith("rt @"))
        affected = set(b[b[col].isin(shared)].ID)
        rem = sorted(te - affected)
        out[var] = {
            "n_unique_test_texts": len(test_unique), "n_shared": len(shared),
            "share_pct": 100.0 * len(shared) / len(test_unique),
            "n_shared_retweets": rt, "retweet_pct": 100.0 * rt / max(1, len(shared)),
            "affected_test_users": len(affected), "remaining_test_users": len(rem),
            "remaining_bots": int(users.loc[rem, "label"].sum()),
            "remaining_humans": int((users.loc[rem, "label"] == 0).sum()),
        }
        out[var]["_remaining_ids"] = rem
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = audit(a.users, a.protocol)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                          if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))
