"""Grid runner for pooled protocols (random_<s>, chrono, rolling_<k>) on a user set.

Each (protocol, configuration, classifier, run) cell is fitted on the protocol's training users
only and evaluated on its test users. Per-cell predictions are cached as .npz (resumable);
metrics.csv is rebuilt from all cached cells at the end.

The official protocol is NOT handled here (see official.py and its test-access guard).

Example:
  .env\\python.exe code\\run_grid.py --users train_subset --tag repro_main \\
      --protocols random chrono --configs all13 --clfs LR SVM RF XGB MLP
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

_STORE = {}


def _store(text, ner, age):
    from features import FeatureStore
    k = (text, ner, age)
    if k not in _STORE:
        _STORE[k] = FeatureStore(text=text, ner=ner, age=age)
    return _STORE[k]


def protocol_for_run(protocol: str, run: int) -> str:
    return f"random_{run}" if protocol == "random" else protocol


def cell_path(outdir: Path, protocol, config, clf, run) -> Path:
    return outdir / "preds" / f"{protocol}__{config}__{clf}__run{run}.npz"


def fit_cell(users, protocol, config, clf, run, text, ner, age, svm_dual, outdir, inner_jobs):
    from threadpoolctl import threadpool_limits
    import models
    from features import labels
    from splits import load_split
    p = cell_path(outdir, protocol, config, clf, run)
    if p.exists():
        return str(p)
    if protocol == "official" or protocol.startswith("official"):
        raise RuntimeError("official protocol must go through official.py")
    sp = load_split(users, protocol_for_run(protocol, run))
    fs = _store(text, ner, age)
    tr, te = sp["train"], sp["test"]
    Xtr, Xte = fs.X(config, tr), fs.X(config, te)
    ytr, yte = labels(tr), labels(te)
    t0 = time.time()
    with threadpool_limits(limits=inner_jobs):
        m = models.make(clf, run, n_jobs=inner_jobs, svm_dual=svm_dual)
        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        sc = models.scores(m, Xte)
        prob = m.predict_proba(Xte)[:, 1] if clf != "SVM" else np.full(len(te), np.nan)
    # leakage evidence: scaler fitted on the training users only
    n_seen = -1
    if clf in C.SCALED:
        n_seen = int(m.steps[0][1].n_samples_seen_)
        assert n_seen == len(tr)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, ids=np.array(te), y=yte, pred=pred, score=sc, prob=prob,
             n_train=len(tr), n_seen=n_seen, fit_seconds=time.time() - t0)
    os.replace(tmp, p)
    return str(p)


def collect(outdir: Path) -> pd.DataFrame:
    from metrics import all_metrics
    rows = []
    for f in sorted((outdir / "preds").glob("*.npz")):
        protocol, config, clf, run = f.stem.split("__")
        z = np.load(f)
        prob = z["prob"] if not np.isnan(z["prob"]).all() else None
        m = all_metrics(z["y"], z["pred"], z["score"], prob)
        rows.append({"protocol": protocol, "config": config, "clf": clf, "run": int(run[3:]),
                     "n_train": int(z["n_train"]), **m})
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "metrics.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", required=True, choices=["train_subset", "all"])
    ap.add_argument("--tag", required=True, help="output folder name under --root")
    ap.add_argument("--root", default="repro")
    ap.add_argument("--protocols", nargs="+", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--clfs", nargs="+", default=list(C.CLASSIFIERS))
    ap.add_argument("--runs", nargs="+", type=int, default=list(C.RUNS))
    ap.add_argument("--text", default=C.DEFAULT_TEXT)
    ap.add_argument("--ner", default=C.DEFAULT_NER, choices=["total3", "totalall"])
    ap.add_argument("--age", default=C.DEFAULT_AGE, choices=["float", "int"])
    ap.add_argument("--svm-dual", default="auto", choices=["auto", "true", "false"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.users == "all":
        guard = C.OUT / "STAGE5_ALLOWED"
        if not guard.exists():
            sys.exit("pooled 'all' grids are Stage 5 work; create outputs/STAGE5_ALLOWED to enable")
    configs = C.MAIN_CONFIGS if a.configs == ["all13"] else a.configs
    svm_dual = {"auto": "auto", "true": True, "false": False}[a.svm_dual]
    outdir = C.OUT / a.root / a.tag
    outdir.mkdir(parents=True, exist_ok=True)
    meta = vars(a).copy()
    meta["configs"] = configs
    (outdir / "run_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    cells = [(p, c, k, r) for p in a.protocols for c in configs for k in a.clfs for r in a.runs]
    # heavy (RF on wide inputs) first for better load balance
    cells.sort(key=lambda x: (x[2] not in ("RF", "MLP"), "TEXT" not in C.CONFIGS[x[1]]))
    inner = max(1, (os.cpu_count() or 16) // a.jobs)
    t0 = time.time()
    print(f"{len(cells)} cells, {a.jobs} workers x {inner} threads -> {outdir}", flush=True)
    done = 0
    for res in Parallel(n_jobs=a.jobs, backend="loky", return_as="generator_unordered")(
            delayed(fit_cell)(a.users, p, c, k, r, a.text, a.ner, a.age, svm_dual, outdir, inner)
            for p, c, k, r in cells):
        done += 1
        if done % 25 == 0 or done == len(cells):
            print(f"{done}/{len(cells)} ({time.time() - t0:.0f}s)", flush=True)
    df = collect(outdir)
    print("metrics rows:", len(df))


if __name__ == "__main__":
    main()
