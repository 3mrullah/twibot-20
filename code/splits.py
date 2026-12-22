"""Splits for every protocol and user set. Writes outputs/cache/splits/<userset>/<name>.json.

User sets
  train_subset : tweet-bearing accounts of train.json (8,223)    -- E1 sanity check only
  all          : tweet-bearing accounts of train+dev+test (11,746) -- main analysis
  official     : official files (train fit / dev select / test once) -- tweet-bearing; the 10
                 tweetless test (and 15 dev) accounts are handled by the declared fallback (D3)

Protocols
  random_<seed> : stratified 80/20 (sklearn train_test_split, random_state = seed) over the
                  user list in canonical (file) order
  chrono        : stable sort by (created_at, canonical order); oldest floor(0.8 N) train;
                  a creation-time tie crossing the boundary is moved entirely to train (reported)
  rolling_<k>   : boundaries floor(0.6N), floor(0.7N), floor(0.8N), floor(0.9N), N; fold k trains
                  on everything before boundary k and tests on the next block
  official      : train.json / dev.json / test.json membership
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


def user_set(name: str) -> pd.DataFrame:
    u = pd.read_parquet(C.CACHE / "users.parquet").sort_values("uidx")
    u = u[~u.tweetless]
    if name == "train_subset":
        u = u[u.source == "train"]
    elif name in ("all", "official"):
        pass
    else:
        raise ValueError(name)
    return u.reset_index(drop=True)


def chrono_order(u: pd.DataFrame) -> np.ndarray:
    return np.lexsort((u.uidx.values, u.created_at.values))   # primary key created_at


def _boundary_with_ties(created_sorted, b):
    """Move a tie group crossing boundary b into train. Returns (b_adj, moved)."""
    b0 = b
    while 0 < b < len(created_sorted) and created_sorted[b] == created_sorted[b - 1]:
        b += 1
    return b, b - b0


def make_splits(name: str) -> dict:
    u = user_set(name)
    ids = u.ID.to_numpy()
    y = u.label.to_numpy()
    out = {}
    if name == "official":
        out["official"] = {"train": ids[u.source == "train"].tolist(),
                           "dev": ids[u.source == "dev"].tolist(),
                           "test": ids[u.source == "test"].tolist()}
        return out
    N = len(u)
    idx = np.arange(N)
    for s in C.RUNS:
        tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=s)
        out[f"random_{s}"] = {"train": ids[np.sort(tr)].tolist(), "test": ids[np.sort(te)].tolist()}
    order = chrono_order(u)
    cs = u.created_at.values[order]
    b, moved = _boundary_with_ties(cs, int(np.floor(0.8 * N)))
    out["chrono"] = {"train": ids[order[:b]].tolist(), "test": ids[order[b:]].tolist(),
                     "tie_moved": int(moved)}
    bounds = [int(np.floor(f * N)) for f in (0.6, 0.7, 0.8, 0.9)] + [N]
    adj = []
    for bb in bounds[:-1]:
        b2, mv = _boundary_with_ties(cs, bb)
        adj.append((b2, mv))
    adj.append((N, 0))
    for k in range(4):
        b_tr, mv = adj[k]
        b_te = adj[k + 1][0]
        out[f"rolling_{k + 1}"] = {"train": ids[order[:b_tr]].tolist(),
                                   "test": ids[order[b_tr:b_te]].tolist(), "tie_moved": int(mv)}
    return out


def summarize(name: str, sp: dict) -> dict:
    u = user_set(name).set_index("ID")
    summ = {}
    for k, v in sp.items():
        s = {}
        for part in ("train", "dev", "test"):
            if part not in v:
                continue
            sub = u.loc[v[part]]
            s[part] = {"n": len(sub), "bots": int(sub.label.sum()), "humans": int((sub.label == 0).sum()),
                       "bot_share": float(sub.label.mean()),
                       "created_min": str(sub.created_at.min()), "created_max": str(sub.created_at.max())}
        if "tie_moved" in v:
            s["tie_moved"] = v["tie_moved"]
        summ[k] = s
    return summ


def load_split(userset: str, protocol: str) -> dict:
    with open(C.CACHE / "splits" / userset / f"{protocol}.json", encoding="utf-8") as fh:
        return json.load(fh)


def main():
    for name in ("train_subset", "all", "official"):
        d = C.CACHE / "splits" / name
        d.mkdir(parents=True, exist_ok=True)
        sp = make_splits(name)
        for k, v in sp.items():
            with open(d / f"{k}.json", "w", encoding="utf-8") as fh:
                json.dump(v, fh)
        summ = summarize(name, sp)
        with open(d / "_summary.json", "w", encoding="utf-8") as fh:
            json.dump(summ, fh, indent=2)
        print(name, json.dumps({k: {p: (x["n"], x["bots"], x["humans"]) for p, x in v.items()
                                    if isinstance(x, dict)} for k, v in summ.items()}))


if __name__ == "__main__":
    main()
