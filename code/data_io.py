"""Loading of the labelled TwiBot-20 files with runtime guards.

Guards
------
* Only data/train.json, data/dev.json and data/test.json can be opened (support.json never).
* Each record is reduced to the keys in config.ALLOWED_KEYS immediately after parsing;
  'neighbor' and 'domain' are discarded unread.
* Official-test labels for the *official* protocol are only released by
  official_test_labels(), which requires a frozen, hash-verified outputs/official/selection.json.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import config as C


class GuardError(RuntimeError):
    pass


def _check_path(name: str) -> Path:
    if name not in C.LABELLED_FILES:
        raise GuardError(f"refusing to open data file '{name}': only {C.LABELLED_FILES} allowed")
    return C.DATA / f"{name}.json"


def clean(v):
    """Profile strings carry a trailing space; 'None ' means missing."""
    if v is None:
        return None
    s = str(v).strip()
    return None if s in ("None", "") else s


def parse_created(s: str) -> datetime:
    return datetime.strptime(s.strip(), "%a %b %d %H:%M:%S %z %Y")


def load_file(name: str) -> list[dict]:
    path = _check_path(name)
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    out = []
    for r in raw:
        rec = {k: r.get(k) for k in C.ALLOWED_KEYS}   # neighbor/domain dropped unread
        rec["source"] = name
        out.append(rec)
    del raw
    return out


def load_all() -> list[dict]:
    recs = []
    for f in C.LABELLED_FILES:
        recs.extend(load_file(f))
    return recs


# ---------------------------------------------------------------- official-test guard
SELECTION = C.OUT / "official" / "selection.json"
SELECTION_HASH = C.OUT / "official" / "selection.sha256"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def selection_frozen(selection: Path = SELECTION, hash_file: Path = SELECTION_HASH) -> bool:
    if not (selection.exists() and hash_file.exists()):
        return False
    want = hash_file.read_text(encoding="utf-8").split()[0].strip()
    return sha256_file(selection) == want


def official_test_labels(users_df, selection: Path = SELECTION, hash_file: Path = SELECTION_HASH):
    """Return {ID: label} for official-test users, only after the selection is frozen."""
    if not selection_frozen(selection, hash_file):
        raise GuardError("official-test labels requested before outputs/official/selection.json "
                         "was frozen and hash-verified")
    sub = users_df[users_df["source"] == "test"]
    return dict(zip(sub["ID"], sub["label"]))
