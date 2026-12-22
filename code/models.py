"""The five classifiers exactly as Table 3 (fixed hyperparameters, no tuning).

Scaling only inside the LR / SVM / MLP pipelines. Class weighting only for LR / SVM / RF.
random_state = run for RF, XGB, MLP. LinearSVC uses sklearn's default 'dual' unless the
E1 variant 'svm_dual' is passed. n_jobs of RF / XGB only changes speed, not results.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


def make(clf: str, run: int, n_jobs: int = -1, svm_dual="auto"):
    hp = dict(C.HP[clf])
    if clf == "LR":
        m = LogisticRegression(**hp)
    elif clf == "SVM":
        m = LinearSVC(dual=svm_dual, **hp)
    elif clf == "RF":
        hp["n_jobs"] = n_jobs
        m = RandomForestClassifier(random_state=run, **hp)
    elif clf == "XGB":
        m = XGBClassifier(random_state=run, n_jobs=n_jobs, **hp)
    elif clf == "MLP":
        m = MLPClassifier(random_state=run, **hp)
    else:
        raise ValueError(clf)
    if clf in C.SCALED:
        return make_pipeline(StandardScaler(), m)
    return m


def scores(model, X) -> np.ndarray:
    """Continuous score for the bot class: probability, or decision value for Linear SVM."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)
