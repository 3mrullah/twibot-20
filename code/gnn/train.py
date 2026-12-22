"""Fits of the BotRGCN-style RGCN on the labelled subgraph and its controls
(design: outputs/gnn/design_frozen.json, SHA-256 in outputs/gnn/design_hash.txt).

Models
  RGCN         main edge set
  NOGRAPH      control (a): identical network, all edges removed
  RGCN_NOOWN   control (c): messages into i only along edges listed by the neighbour
  DEGNULL_XGB  control (b): XGBoost on degree features + neighbor-null indicator
  DEG_XGB      descriptive companion of (b): degree features only

Pooled protocols (split files outputs/cache/splits/all/*.json):
  .env\\python.exe code\\gnn\\train.py pooled [--seedcheck]
Official protocol (train fit / dev early stopping / test predicted without labels):
  .env\\python.exe code\\gnn\\train.py official_fit
  .env\\python.exe code\\gnn\\train.py official_freeze
(official-test labels are obtained once, in code/gnn/analyze.py official, through data_io's guard)

Prediction files: outputs/gnn/preds/<split>__<model>__run<seed>.npz (pooled; y stored as in the main
grid) and outputs/gnn/official/preds/<model>__run<seed>.npz (dev with y; test WITHOUT y).
Every file records leakage evidence: training node count and ID hash, training-graph hash and edge
count, number of evaluated accounts present in the training graph (must be 0), number of labels
entering the training loss and whether any evaluated account is among them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
import graph as G  # noqa: E402
from model import BotRGCNStyle, rel_tensors  # noqa: E402

OUT = C.OUT / "gnn"
PREDS = OUT / "preds"
OFF = OUT / "official"
NETS = {"RGCN": "main", "NOGRAPH": "none", "RGCN_NOOWN": "noown"}
XGBS = ("DEGNULL_XGB", "DEG_XGB")
HP = dict(max_epochs=200, patience=30, lr=1e-3, weight_decay=5e-3, val_frac=0.1, threads=8)
POOLED = [f"random_{s}" for s in C.RUNS] + ["chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"]

torch.use_deterministic_algorithms(True)
torch.set_num_threads(HP["threads"])


def sha_ids(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


# ------------------------------------------------------------------ inputs (cached features only)
class Inputs:
    def __init__(self):
        ids = (C.CACHE / "text_ids.txt").read_text(encoding="utf-8").split("\n")
        self.row = {i: k for k, i in enumerate(ids)}
        self.text = np.load(C.CACHE / "text_meanpool.npy").astype(np.float32)
        prof = pd.read_parquet(C.CACHE / "profile.parquet").set_index("ID")
        u = pd.read_parquet(C.CACHE / "users.parquet").set_index("ID")
        num = pd.DataFrame({"followers": prof.followers, "friends": prof.friends,
                            "favourites": prof.favourites, "statuses": prof.statuses,
                            "active_days": prof.age_days,
                            "screen_name_len": u.loc[prof.index, "p_screen_name"].fillna("").map(len).astype(float)})
        cat = pd.DataFrame({c: u.loc[prof.index, f"p_{c}"].map({"True": 1.0, "False": 0.0})
                            for c in ("verified", "protected", "default_profile", "default_profile_image",
                                      "geo_enabled", "profile_use_background_image")})
        assert not cat.isna().any().any() and np.isfinite(num.to_numpy()).all()
        self.num, self.cat = num, cat

    def get(self, ids, stats):
        xt = self.text[[self.row[i] for i in ids]]
        xn = (self.num.loc[ids].to_numpy(np.float64) - stats[0]) / stats[1]
        xc = self.cat.loc[ids].to_numpy(np.float64)
        return (torch.tensor(xt), torch.tensor(xn, dtype=torch.float32), torch.tensor(xc, dtype=torch.float32))

    def stats(self, train_ids):
        a = self.num.loc[train_ids].to_numpy(np.float64)
        sd = a.std(axis=0)
        return a.mean(axis=0), np.where(sd > 0, sd, 1.0)


_INP = None


def inputs():
    global _INP
    if _INP is None:
        _INP = Inputs()
    return _INP


def labels(ids):
    """Labels from users.parquet (pooled protocols as in the main grid; official: train/dev only)."""
    u = pd.read_parquet(C.CACHE / "users.parquet", columns=["ID", "label", "source"]).set_index("ID")
    return u.loc[ids, "label"].to_numpy()


# ------------------------------------------------------------------ neural fit
def fit_net(mode, seed, T, fit_idx, y_fit, val_nodes, val_idx, y_val, evals):
    """T: training-graph node IDs. fit_idx: positions in T whose labels enter the loss.
    val_nodes: node IDs of the validation graph (T itself for pooled); val_idx positions in val_nodes.
    evals: {name: node ID list of the evaluation graph (T + evaluated accounts)}; returns logits for
    every node of each evaluation graph."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    inp = inputs()
    st = inp.stats(T)
    gT = G.subgraph(T, mode)
    XT, relT = inp.get(T, st), rel_tensors(gT, len(T))
    if val_nodes is T:
        XV, relV = XT, relT
    else:
        gV = G.subgraph(val_nodes, mode)
        XV, relV = inp.get(val_nodes, st), rel_tensors(gV, len(val_nodes))
    net = BotRGCNStyle()
    opt = torch.optim.Adam(net.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    fi = torch.as_tensor(fit_idx, dtype=torch.long)
    yf = torch.as_tensor(y_fit, dtype=torch.long)
    vi = torch.as_tensor(val_idx, dtype=torch.long)
    yv = torch.as_tensor(y_val, dtype=torch.long)
    best, best_ep, best_state, wait, curve = np.inf, -1, None, 0, []
    for ep in range(HP["max_epochs"]):
        net.train()
        opt.zero_grad()
        loss = F.cross_entropy(net(*XT, relT)[fi], yf)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(net(*XV, relV)[vi], yv))
        curve.append((float(loss.detach()), vl))
        if vl < best - 1e-12:
            best, best_ep, wait = vl, ep, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= HP["patience"]:
                break
    net.load_state_dict(best_state)
    net.eval()
    out = {}
    with torch.no_grad():
        for name, nodes in evals.items():
            g = G.subgraph(nodes, mode)
            out[name] = (net(*inp.get(nodes, st), rel_tensors(g, len(nodes))).numpy(), g)
    meta = {"best_epoch": best_ep, "best_val_loss": best, "epochs_run": len(curve),
            "train_graph_hash": gT["hash"], "train_graph_directed_edges": gT["n_directed_edges"],
            "train_graph_messages": gT["n_messages"], "n_train_nodes": len(T),
            "n_loss_labels": int(len(fit_idx)), "curve": np.array(curve)}
    return out, meta


def xgb_fit(model, seed, T, yT, evals):
    import models
    nul = G.null_map()

    def feats(nodes):
        d = G.degree_features(nodes)
        if model == "DEGNULL_XGB":
            d = np.column_stack([d, np.array([float(nul[i]) for i in nodes])])
        return d
    gT = G.subgraph(T, "main")
    m = models.make("XGB", seed, n_jobs=8)
    m.fit(feats(T), yT)
    out = {}
    for name, (nodes, k0) in evals.items():
        X = feats(nodes)[k0:]
        out[name] = (m.predict(X), m.predict_proba(X)[:, 1])
    return out, {"train_graph_hash": gT["hash"], "train_graph_directed_edges": gT["n_directed_edges"],
                 "n_train_nodes": len(T), "n_loss_labels": len(T)}


def softmax1(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


# ------------------------------------------------------------------ pooled
def pooled_one(split, model, seed):
    from sklearn.model_selection import train_test_split
    from splits import load_split
    p = PREDS / f"{split}__{model}__run{seed}.npz"
    if p.exists():
        return p
    sp = load_split("all", split)
    T, te = list(sp["train"]), list(sp["test"])
    assert not (set(T) & set(te))
    yT = labels(T)
    t0 = time.time()
    E = T + te
    if model in NETS:
        pos = np.arange(len(T))
        fit_idx, val_idx = train_test_split(pos, test_size=HP["val_frac"], stratify=yT, random_state=seed)
        fit_idx, val_idx = np.sort(fit_idx), np.sort(val_idx)
        out, meta = fit_net(NETS[model], seed, T, fit_idx, yT[fit_idx], T, val_idx, yT[val_idx], {"test": E})
        lg = out["test"][0][len(T):]
        pred, prob = lg.argmax(1), softmax1(lg)
        curve = meta.pop("curve")
    else:
        out, meta = xgb_fit(model, seed, T, yT, {"test": (E, len(T))})
        pred, prob = out["test"]
        curve = np.zeros((0, 2))
        fit_idx = np.arange(len(T))
    yte = labels(te)
    PREDS.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, ids=np.array(te), y=yte, pred=pred.astype(np.int64), prob=prob, score=prob, curve=curve,
             fit_ids=np.array(T)[fit_idx], train_ids_sha=sha_ids(T), n_test_in_train_graph=len(set(T) & set(te)),
             fit_seconds=time.time() - t0, meta=json.dumps(meta))
    os.replace(tmp, p)
    return p


def run_pooled(seedcheck: bool, only=None):
    jobs = [(s, m, int(s.split("_")[1]) if s.startswith("random") else r)
            for s in POOLED for m in list(NETS) + list(XGBS)
            for r in ([None] if s.startswith("random") else C.RUNS)]
    if seedcheck:
        jobs += [(f"random_{k}", m, r) for k in C.RUNS for m in NETS for r in C.RUNS if r != k]
    if only:
        jobs = [j for j in jobs if j[0] in only]
    t0 = time.time()
    for n, (s, m, r) in enumerate(jobs, 1):
        pooled_one(s, m, r)
        if n % 10 == 0 or n == len(jobs):
            print(f"{n}/{len(jobs)} {s} {m} run{r} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ official
def official_ids():
    from splits import load_split
    so = load_split("official", "official")
    return so["train"], so["dev"], so["test"]


def official_fit():
    if (OFF / "official_freeze.json").exists():
        sys.exit("official predictions already frozen; refusing to refit")
    tr, dev, te = official_ids()
    assert (len(tr), len(dev), len(te)) == (8223, 2350, 1173)
    u = pd.read_parquet(C.CACHE / "users.parquet").set_index("ID")
    assert (u.loc[te, "source"] == "test").all()
    ytr, ydev = labels(tr), labels(dev)        # official-test labels are never requested here
    (OFF / "preds").mkdir(parents=True, exist_ok=True)
    for model in list(NETS) + list(XGBS):
        for seed in C.RUNS:
            p = OFF / "preds" / f"{model}__run{seed}.npz"
            if p.exists():
                continue
            t0 = time.time()
            if model in NETS:
                Vn = tr + dev
                val_idx = np.arange(len(tr), len(Vn))
                out, meta = fit_net(NETS[model], seed, tr, np.arange(len(tr)), ytr, Vn, val_idx, ydev,
                                    {"dev": Vn, "test": tr + te})
                ld, lt = out["dev"][0][len(tr):], out["test"][0][len(tr):]
                dpred, dprob, tpred, tprob = ld.argmax(1), softmax1(ld), lt.argmax(1), softmax1(lt)
                curve = meta.pop("curve")
            else:
                out, meta = xgb_fit(model, seed, tr, ytr, {"dev": (tr + dev, len(tr)), "test": (tr + te, len(tr))})
                (dpred, dprob), (tpred, tprob) = out["dev"], out["test"]
                curve = np.zeros((0, 2))
            np.savez(p, dev__ids=np.array(dev), dev__y=ydev, dev__pred=dpred.astype(np.int64), dev__prob=dprob,
                     test__ids=np.array(te), test__pred=tpred.astype(np.int64), test__prob=tprob, curve=curve,
                     train_ids_sha=sha_ids(tr), n_test_in_train_graph=len(set(tr) & set(te)),
                     n_dev_in_train_graph=len(set(tr) & set(dev)), fit_seconds=time.time() - t0,
                     meta=json.dumps(meta))
            print(model, seed, f"{time.time() - t0:.0f}s", flush=True)


def official_freeze():
    fz = OFF / "official_freeze.json"
    if fz.exists():
        sys.exit("already frozen")
    files = sorted((OFF / "preds").glob("*.npz"))
    assert len(files) == 5 * (len(NETS) + len(XGBS))
    rec = {"written_utc": datetime.now(timezone.utc).isoformat(),
           "design_sha256": hashlib.sha256((OUT / "design_frozen.json").read_bytes()).hexdigest(),
           "note": "official-test predictions written without labels; labels are requested once afterwards "
                   "through data_io.official_test_labels",
           "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    fz.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2)[:600])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["pooled", "official_fit", "official_freeze", "one"])
    ap.add_argument("--seedcheck", action="store_true")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--split")
    ap.add_argument("--model")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.phase == "pooled":
        run_pooled(a.seedcheck, a.only)
    elif a.phase == "one":
        print(pooled_one(a.split, a.model, a.seed))
    elif a.phase == "official_fit":
        official_fit()
    else:
        official_freeze()
