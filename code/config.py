"""Central configuration: paths, constants, seeds and the fixed Table 3 hyperparameters.

Every experiment script imports from here; nothing else hard-codes paths or settings.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
CACHE = OUT / "cache"
PREREG = OUT / "prereg"
LOGS = ROOT / "logs"

# Only these three files are ever opened. support.json is never read (runtime guard in data_io).
LABELLED_FILES = ("train", "dev", "test")
# Only these record keys are kept after parsing; 'neighbor' and 'domain' are discarded unread.
ALLOWED_KEYS = ("ID", "profile", "tweet", "label")

# Single reference date (D9) for account age and any rate feature.
AGE_REF_DATE = datetime(2022, 1, 1, tzinfo=timezone.utc)

RUNS = (0, 1, 2, 3, 4)
BOOT_SEED = 20261130
BOOT_B = 1000
BOOT_B_TABLE12 = 2000
TSNE_SEED = 42

ROBERTA = "roberta-base"
MAX_LEN = 512
NER_MAX_TWEETS = 50
SPACY_MODEL = "en_core_web_sm"

# Implementation variant fixed by the E1 ambiguity check (outputs/repro/variant_probe.csv):
#   text : stored tweets (each ends with a newline) joined by a single space, whole string stripped,
#          RoBERTa truncation to 512 tokens  -> outputs/cache/text_concat_raw_space.npy
#   NER  : 'total' = all entities detected by the model (any label); density = total / min(n, 50)
#   age  : (2022-01-01 UTC - created_at) in fractional days
DEFAULT_TEXT = "concat_raw_space"
DEFAULT_NER = "totalall"
DEFAULT_AGE = "float"

CLASSIFIERS = ("LR", "SVM", "RF", "XGB", "MLP")
CLF_NAMES = {"LR": "Logistic Regression", "SVM": "Linear SVM", "RF": "Random Forest",
             "XGB": "XGBoost", "MLP": "MLP"}

# Fixed hyperparameters (paper Table 3). Nothing here is ever tuned.
HP = {
    "LR": dict(solver="lbfgs", max_iter=2000, class_weight="balanced"),
    "SVM": dict(max_iter=5000, class_weight="balanced"),
    "RF": dict(n_estimators=300, class_weight="balanced", n_jobs=-1),
    "XGB": dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.9,
                colsample_bytree=0.9, objective="binary:logistic", eval_metric="logloss",
                tree_method="hist"),
    "MLP": dict(hidden_layer_sizes=(256, 128), activation="relu", solver="adam", alpha=1e-4,
                batch_size=128, learning_rate_init=1e-3, max_iter=80, early_stopping=True),
}
SCALED = {"LR", "SVM", "MLP"}

# Feature-group columns (profile groups; see profile_features.py)
META_COLS = ["log_followers", "log_friends", "log_listed", "verified", "protected", "age_days"]
ACT_COLS = ["log_statuses", "ff_ratio"]
NER_COLS = ["ner_per", "ner_org", "ner_loc", "ner_total", "ner_density"]

# Configurations: list of blocks. 'TEXT' is replaced by the chosen text representation.
CONFIGS = {
    "F1": ["TEXT"],
    "F2": ["NER"],
    "F3": ["META"],
    "F4": ["ACT"],
    "F5": ["VERIFIED"],
    "F6": ["META_NOVER"],
    "F7": ["META", "ACT"],
    "F8": ["TEXT", "NER"],
    "F9": ["TEXT", "META"],
    "F10": ["TEXT", "ACT"],
    "F11": ["TEXT", "META", "ACT"],
    "F12": ["NER", "META", "ACT"],
    "F13": ["TEXT", "NER", "META", "ACT"],
    # diagnostics
    "F13noVer": ["TEXT", "NER", "META_NOVER", "ACT"],   # Table 10, "Full without verification"
    "F14": ["AGE"],                                      # E8 age only
    "F15": ["META_NOAGE"],                               # E8 Metadata without age
    "F16": ["TEXT", "NER", "META_NOAGE", "ACT"],         # E8 Full without age
}
MAIN_CONFIGS = [f"F{i}" for i in range(1, 14)]
TEXT_CONFIGS = [c for c, b in CONFIGS.items() if "TEXT" in b]
