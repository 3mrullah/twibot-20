"""Explicit, separate reader for the TwiBot-20 'neighbor' field.

Scope of the reader
-------------------
* This module reads the follow-list field of the three LABELLED files only, for the
  edge-count probe (code/analysis/edge_probe.py) and the graph reference (code/gnn/graph.py).
* support.json is still never opened: the path check is delegated to data_io._check_path, which
  refuses anything but train/dev/test.
* The main pipeline guard (data_io.load_file / config.ALLOWED_KEYS) is unchanged: every experiment
  script keeps discarding the field unread. Only those two scripts may import this module
  (enforced by check 3 of code/tests/test_leakage.py).

Returned structure: {account ID (str): {"following": [ID, ...], "follower": [ID, ...]} or None}
The record field name is held in a constant so that the access pattern is explicit and auditable.
"""
from __future__ import annotations

import json

import data_io

FIELD = "neighbor"          # the only extra record key this module reads (besides ID)
SUBKEYS = ("following", "follower")


def read_neighbors(name: str) -> dict:
    """Return {ID: {'following': [...], 'follower': [...]} | None} for one labelled file."""
    path = data_io._check_path(name)          # raises GuardError for anything but train/dev/test
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    out = {}
    for r in raw:
        nb = r.get(FIELD)
        if nb is None:
            out[str(r["ID"])] = None
            continue
        out[str(r["ID"])] = {k: [str(x) for x in (nb.get(k) or [])] for k in SUBKEYS}
    del raw
    return out


def read_all() -> dict:
    """{file name: {ID: neighbour record | None}} for train, dev, test."""
    return {f: read_neighbors(f) for f in ("train", "dev", "test")}
