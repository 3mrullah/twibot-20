"""Convert prediction files between the full form and the form shared in this repository.

TwiBot-20 is distributed by its authors, so the shared files under outputs/ contain neither account
identifiers nor gold labels. In every .npz file
  * an array of account identifiers  <name>  is stored as  <name>__uidx , the position of the account in
    the labelled data (train.json, then dev.json, then test.json, in file order; 0-based), plus the string
    width <name>__width;
  * the gold-label arrays (y, dev__y) are left out and their names are listed in  labels_removed.
All other arrays (predictions, scores, probabilities, learning curves, fit metadata) are unchanged.

With data/train.json, data/dev.json and data/test.json in place, restore the files used by the analysis
scripts (written in place, original key order and data types):

    python tools/prediction_files.py restore

Authors' direction (full -> shared):  python tools/prediction_files.py share SRC_OUTPUTS DST_OUTPUTS
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABEL_OF = {"y": "ids", "dev__y": "dev__ids"}
SKIP_PARTS = {"cache", "models", "sources"}
_IDS = _LAB = _POS = None


def is_id_key(k):
    return k in ("ids", "fit_ids") or k.endswith("__ids")


def load_index(data_dir):
    ids, lab = [], []
    for name in ("train", "dev", "test"):
        with open(Path(data_dir) / f"{name}.json", encoding="utf-8") as fh:
            for rec in json.load(fh):
                ids.append(str(rec["ID"]))
                lab.append(int(rec["label"]))
    return np.array(ids), np.array(lab, dtype=np.int64)


def _init(ids, lab):
    global _IDS, _LAB, _POS
    _IDS, _LAB = ids, lab
    _POS = {a: i for i, a in enumerate(ids)}


def share_arrays(z):
    out, removed = {}, []
    for k in z.files:
        a = z[k]
        if is_id_key(k):
            out[k + "__uidx"] = np.array([_POS[i] for i in a], dtype=np.int32)
            out[k + "__width"] = np.int32(a.dtype.itemsize // 4)
        elif k in LABEL_OF:
            if not np.array_equal(a, _LAB[[_POS[i] for i in z[LABEL_OF[k]]]]):
                raise ValueError(f"{k} differs from the dataset labels")
            removed.append(k)
        else:
            out[k] = a
    out["labels_removed"] = np.array(removed, dtype="<U8")
    out["key_order"] = np.array(z.files)
    return out


def restore_arrays(z):
    out = {}
    for k in z["key_order"]:
        k = str(k)
        if is_id_key(k):
            out[k] = _IDS[z[k + "__uidx"]].astype(f"<U{int(z[k + '__width'])}")
        elif k in LABEL_OF:
            out[k] = _LAB[z[LABEL_OF[k] + "__uidx"]]
        else:
            out[k] = z[k]
    return out


def _share_one(job):
    src, dst = job
    with np.load(src) as z:
        out = share_arrays(z)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **out)


def _restore_one(path):
    with np.load(path) as z:
        if "key_order" not in z.files:
            return 0
        out = restore_arrays(z)
    tmp = str(path) + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, path)
    return 1


def npz_files(root):
    return [p for p in sorted(Path(root).rglob("*.npz"))
            if not SKIP_PARTS & set(p.relative_to(root).parts)]


def main(argv):
    if argv[:1] == ["restore"] and len(argv) == 1:
        files = npz_files(ROOT / "outputs")
        with ProcessPoolExecutor(6, initializer=_init, initargs=load_index(ROOT / "data")) as ex:
            n = sum(ex.map(_restore_one, files, chunksize=32))
        print(f"restored {n} of {len(files)} files")
    elif argv[:1] == ["share"] and len(argv) == 3:
        src, dst = Path(argv[1]), Path(argv[2])
        jobs = [(p, dst / p.relative_to(src)) for p in npz_files(src)]
        with ProcessPoolExecutor(6, initializer=_init, initargs=load_index(ROOT / "data")) as ex:
            list(ex.map(_share_one, jobs, chunksize=32))
        print(f"wrote {len(jobs)} files")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
