"""Labelled-subgraph construction for the BotRGCN-style RGCN (round 2, item B1; design
outputs/gnn/design_frozen.json).

The follow lists are read ONLY through code/neighbor_io.py (train/dev/test; the 5 GB support file is never
opened). The edge table is cached once in outputs/gnn/cache/edges.csv (+ null.csv) and every GNN
script reads that cache.

Edge table: one row per directed relation 'src follows dst' among the 11,746 analysis-set accounts,
deduplicated over both lists; columns by_src (dst in following(src)) and by_dst (src in follower(dst))
record whose own list produced the edge.

Graph objects (numpy, node order = the given ID list):
  rel 0 'followee': messages into i from j where i follows j   (edge i->j)
  rel 1 'follower': messages into i from j where j follows i   (edge j->i)
  mode 'main'  : every edge among the node set is used
  mode 'noown' : control (c) - a message into i along edge (i,j) is used only if j's own list produced
                 the edge (for i follows j: by_dst; for j follows i: by_src)
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

GCACHE = C.OUT / "gnn" / "cache"


def build_cache():
    import neighbor_io  # only GNN module allowed to import it besides analysis/edge_probe.py
    users = pd.read_parquet(C.CACHE / "users.parquet").sort_values("uidx")
    A = set(users.loc[~users.tweetless, "ID"])
    nb = neighbor_io.read_all()
    rec = {i: v for d in nb.values() for i, v in d.items()}
    by_src, by_dst = set(), set()
    for u, v in rec.items():
        if v is None or u not in A:
            continue
        for w in v["following"]:
            if w in A and w != u:
                by_src.add((u, w))          # u follows w, from u's own list
        for w in v["follower"]:
            if w in A and w != u:
                by_dst.add((w, u))          # w follows u, from u's own list (u = dst)
    union = sorted(by_src | by_dst)
    e = pd.DataFrame(union, columns=["src", "dst"])
    e["by_src"] = [p in by_src for p in union]
    e["by_dst"] = [p in by_dst for p in union]
    GCACHE.mkdir(parents=True, exist_ok=True)
    e.to_csv(GCACHE / "edges.csv", index=False)
    nul = pd.DataFrame({"ID": [i for i in users.ID if i in A]})
    nul["neighbor_null"] = [rec[i] is None for i in nul.ID]
    nul.to_csv(GCACHE / "null.csv", index=False)
    return e, nul


_E = None
_NULL = None


def edges() -> pd.DataFrame:
    global _E
    if _E is None:
        if not (GCACHE / "edges.csv").exists():
            build_cache()
        _E = pd.read_csv(GCACHE / "edges.csv", dtype={"src": str, "dst": str})
    return _E


def null_map() -> dict:
    global _NULL
    if _NULL is None:
        if not (GCACHE / "null.csv").exists():
            build_cache()
        d = pd.read_csv(GCACHE / "null.csv", dtype={"ID": str})
        _NULL = dict(zip(d.ID, d.neighbor_null.astype(bool)))
    return _NULL


def subgraph(ids, mode: str = "main") -> dict:
    """Relations among the given node IDs only. Returns dict with per-relation (dst_idx, src_idx)
    arrays (message from src_idx into dst_idx), the directed edge list used, and a hash."""
    pos = {i: k for k, i in enumerate(ids)}
    e = edges()
    m = e.src.map(pos).notna() & e.dst.map(pos).notna()
    s = e.loc[m, "src"].map(pos).to_numpy(np.int64)
    d = e.loc[m, "dst"].map(pos).to_numpy(np.int64)
    bs = e.loc[m, "by_src"].to_numpy(bool)
    bd = e.loc[m, "by_dst"].to_numpy(bool)
    # rel 0 (followee): into s from d  (s follows d); rel 1 (follower): into d from s
    if mode == "main":
        k0 = np.ones(len(s), bool)
        k1 = np.ones(len(s), bool)
    elif mode == "noown":
        k0 = bd          # message into s along s->d only if d's own list produced it
        k1 = bs          # message into d along s->d only if s's own list produced it
    elif mode == "none":
        k0 = np.zeros(len(s), bool)
        k1 = np.zeros(len(s), bool)
    else:
        raise ValueError(mode)
    rel = [(s[k0], d[k0]), (d[k1], s[k1])]      # (into, from)
    h = hashlib.sha256()
    for a, b in rel:
        h.update(a.tobytes())
        h.update(b.tobytes())
    return {"n": len(ids), "rel": rel, "directed_src": s, "directed_dst": d,
            "n_directed_edges": int(len(s)), "n_messages": [int(len(a)) for a, _ in rel],
            "hash": h.hexdigest()}


def degree_features(ids, g=None) -> np.ndarray:
    """Control (b) features in the graph over `ids` (main mode): out, in, undirected degree, isolated."""
    g = g or subgraph(ids, "main")
    n = g["n"]
    out = np.bincount(g["directed_src"], minlength=n)
    inn = np.bincount(g["directed_dst"], minlength=n)
    und_pairs = set()
    for a, b in zip(g["directed_src"], g["directed_dst"]):
        und_pairs.add((min(a, b), max(a, b)))
    und = np.zeros(n, np.int64)
    for a, b in und_pairs:
        und[a] += 1
        und[b] += 1
    return np.column_stack([out, inn, und, (und == 0).astype(np.int64)]).astype(np.float64)


def train_neighbour_flag(train_ids, test_ids) -> np.ndarray:
    """For each test ID: has >= 1 labelled TRAINING neighbour (main edge set, undirected)."""
    tr = set(train_ids)
    te = set(test_ids)
    e = edges()
    has = set()
    for a, b in zip(e.src, e.dst):
        if a in te and b in tr:
            has.add(a)
        if b in te and a in tr:
            has.add(b)
    return np.array([i in has for i in test_ids])


if __name__ == "__main__":
    e, nul = build_cache()
    und = set(tuple(sorted(p)) for p in zip(e.src, e.dst))
    print({"directed_edges": len(e), "undirected_pairs": len(und),
           "by_src_only": int((e.by_src & ~e.by_dst).sum()), "by_dst_only": int((~e.by_src & e.by_dst).sum()),
           "both": int((e.by_src & e.by_dst).sum()), "nodes": len(nul), "null": int(nul.neighbor_null.sum())})
