"""Longer-training sensitivity run of the graph reference (addendum:
outputs/gnn_longcap/design_addendum.json, SHA-256 in design_addendum_hash.txt).

Calls the unchanged fit functions of code/gnn/train.py with HP['max_epochs'] = 1000 (everything else
unchanged) and writes to outputs/gnn_longcap/. Several worker processes may run at once: each job is
claimed through an exclusive lock file, so no fit is run twice.

  .env\\python.exe code\\gnn\\train_longcap.py work      (pooled + official fits, priority order)
  .env\\python.exe code\\gnn\\train_longcap.py freeze    (hash official-test prediction files)
Official-test labels are requested once, in code/gnn/analyze_longcap.py official, via data_io's guard.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
import train as T  # noqa: E402

CAP = 1000
LC = C.OUT / "gnn_longcap"
ADD = LC / "design_addendum.json"
ADD_HASH = "9f5d07ac72724343a0c04ff58d4e69660921b9de27a148cfcb77365441176390"

T.HP["max_epochs"] = CAP
T.PREDS = LC / "preds"
T.OFF = LC / "official"
LOCKS = LC / "locks"
MODELS = ["RGCN", "NOGRAPH", "RGCN_NOOWN"]        # priority order (addendum)
SPLITS = [f"random_{s}" for s in C.RUNS] + ["chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"]


def check_addendum():
    h = hashlib.sha256(ADD.read_bytes()).hexdigest()
    assert h == ADD_HASH, "design addendum changed after it was hashed"
    assert hashlib.sha256((C.OUT / "gnn" / "design_frozen.json").read_bytes()).hexdigest().startswith("30b2ee60")


def claim(name: str) -> bool:
    LOCKS.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCKS / f"{name}.lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {datetime.now(timezone.utc).isoformat()}".encode())
    os.close(fd)
    return True


def official_one(model, seed):
    """Same code as train.official_fit for one (model, seed), written to outputs/gnn_longcap/official."""
    p = T.OFF / "preds" / f"{model}__run{seed}.npz"
    if p.exists():
        return
    if (T.OFF / "official_freeze.json").exists():
        sys.exit("official longcap predictions already frozen; refusing to refit")
    tr, dev, te = T.official_ids()
    assert (len(tr), len(dev), len(te)) == (8223, 2350, 1173)
    ytr, ydev = T.labels(tr), T.labels(dev)      # official-test labels are never requested here
    (T.OFF / "preds").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Vn = tr + dev
    val_idx = np.arange(len(tr), len(Vn))
    out, meta = T.fit_net(T.NETS[model], seed, tr, np.arange(len(tr)), ytr, Vn, val_idx, ydev,
                          {"dev": Vn, "test": tr + te})
    ld, lt = out["dev"][0][len(tr):], out["test"][0][len(tr):]
    curve = meta.pop("curve")
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, dev__ids=np.array(dev), dev__y=ydev, dev__pred=ld.argmax(1).astype(np.int64),
             dev__prob=T.softmax1(ld), test__ids=np.array(te), test__pred=lt.argmax(1).astype(np.int64),
             test__prob=T.softmax1(lt), curve=curve, train_ids_sha=T.sha_ids(tr),
             n_test_in_train_graph=len(set(tr) & set(te)), n_dev_in_train_graph=len(set(tr) & set(dev)),
             fit_seconds=time.time() - t0, meta=json.dumps({**meta, "max_epochs": CAP}))
    os.replace(tmp, p)


def jobs():
    out = []
    for m in MODELS:
        for s in SPLITS:
            for r in ([int(s.split("_")[1])] if s.startswith("random") else C.RUNS):
                out.append(("pooled", s, m, r))
        for r in C.RUNS:
            out.append(("official", "official", m, r))
    return out


def work():
    check_addendum()
    t0 = time.time()
    J = jobs()
    for n, (kind, s, m, r) in enumerate(J, 1):
        name = f"{s}__{m}__run{r}"
        if not claim(name):
            continue
        t1 = time.time()
        if kind == "pooled":
            T.pooled_one(s, m, r)
        else:
            official_one(m, r)
        print(f"{n}/{len(J)} {name} {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)", flush=True)


def freeze():
    check_addendum()
    fz = T.OFF / "official_freeze.json"
    if fz.exists():
        sys.exit("already frozen")
    files = sorted((T.OFF / "preds").glob("*.npz"))
    rec = {"written_utc": datetime.now(timezone.utc).isoformat(), "design_addendum_sha256": ADD_HASH,
           "parent_design_sha256": hashlib.sha256((C.OUT / "gnn" / "design_frozen.json").read_bytes()).hexdigest(),
           "note": "longer-training official-test predictions written without labels; labels are requested "
                   "once afterwards through data_io.official_test_labels",
           "n_files": len(files),
           "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    fz.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2)[:800])


if __name__ == "__main__":
    {"work": work, "freeze": freeze}[sys.argv[1]]()
