"""Feature assembly from the caches. Every experiment reads features only through FeatureStore.

text representations : concat_raw_space (primary, chosen in E1), concat_space, concat_newline
                       (E1 ambiguity variants only), meanpool (per-tweet mean, E7)
NER variants         : 'total3' (PERSON+ORG+GPE+LOC) or 'totalall' (all spaCy labels)
age variants         : 'float' (seconds/86400) or 'int' (whole days)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

TEXT_FILES = {"concat_space": "text_concat_space.npy", "concat_newline": "text_concat_newline.npy",
              "concat_raw_space": "text_concat_raw_space.npy",
              "meanpool": "text_meanpool.npy"}


class FeatureStore:
    def __init__(self, text=C.DEFAULT_TEXT, ner=C.DEFAULT_NER, age=C.DEFAULT_AGE):
        self.text_name, self.ner_variant, self.age_variant = text, ner, age
        ids = (C.CACHE / "text_ids.txt").read_text(encoding="utf-8").split("\n")
        self.row = {i: k for k, i in enumerate(ids)}
        self.text = np.load(C.CACHE / TEXT_FILES[text]).astype(np.float32)
        assert self.text.shape == (len(ids), 768)
        prof = pd.read_parquet(C.CACHE / "profile.parquet").set_index("ID")
        if age == "int":
            prof["age_days"] = prof["age_days_int"]
        self.prof = prof
        ner_path = C.CACHE / "ner.parquet"
        if ner_path.exists():
            nd = pd.read_parquet(ner_path).set_index("ID")
            suf = "3" if self.ner_variant == "total3" else "all"
            nd = nd.rename(columns={f"ner_total_{suf}": "ner_total",
                                    f"ner_density_{suf}": "ner_density"})
            self.ner = nd[C.NER_COLS]
        else:
            self.ner = None

    def block(self, name: str, ids) -> np.ndarray:
        if name == "TEXT":
            return self.text[[self.row[i] for i in ids]]
        if name == "NER":
            if self.ner is None:
                raise RuntimeError("ner.parquet missing")
            return self.ner.loc[ids].to_numpy(dtype=np.float64)
        cols = {"META": C.META_COLS, "ACT": C.ACT_COLS, "VERIFIED": ["verified"],
                "META_NOVER": [c for c in C.META_COLS if c != "verified"],
                "AGE": ["age_days"],
                "META_NOAGE": [c for c in C.META_COLS if c != "age_days"]}[name]
        return self.prof.loc[ids, cols].to_numpy(dtype=np.float64)

    def X(self, config: str, ids) -> np.ndarray:
        blocks = C.CONFIGS[config]
        mats = [self.block(b, ids) for b in blocks]
        return np.hstack(mats).astype(np.float64) if len(mats) > 1 else mats[0].astype(np.float64)

    def dims(self, config: str) -> int:
        return self.X(config, [next(iter(self.row))]).shape[1]


def labels(ids) -> np.ndarray:
    u = pd.read_parquet(C.CACHE / "users.parquet", columns=["ID", "label"]).set_index("ID")
    return u.loc[ids, "label"].to_numpy()
