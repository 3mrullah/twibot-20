"""E6: re-implementation of the profile-based detector of Yang et al. (2020), "Scalable and
Generalizable Social Bot Detection through Data Selection" (AAAI 2020; arXiv:1911.09179v1).

Feature list verified from Table 1 of arXiv:1911.09179v1 (outputs/external/sources/yang2020_arxiv.txt,
lines 118-154) - 20 features:
  user metadata (8): statuses_count, followers_count, friends_count, favourites_count, listed_count,
                     default_profile, profile_use_background_image, verified
  derived (12)     : tweet_freq = statuses/user_age, followers/friends/favourites/listed growth rate
                     = count/user_age, followers_friends_ratio = followers / max(friends, 1),
                     screen_name_length, num_digits_in_screen_name, name_length, num_digits_in_name,
                     description_length, screen_name_likelihood
  user_age = hours between the probe time and the account creation time (paper, Feature Engineering)
  classifier: random forest with 100 trees (paper, Data Selection section)

Deviations (documented in experiments_report.md):
  D-a probe time: TwiBot-20 gives no per-user probe/collection time. Primary variant uses the single
      reference date of the study (2022-01-01 00:00 UTC, decision D9); sensitivity variant uses the
      latest account-creation timestamp in the labelled data (2020-09-04 07:55:38 UTC) as the probe time.
  D-b screen-name likelihood: the paper estimates bigram likelihoods from >2M collected screen names,
      which are not available. Here the bigram distribution over the 63-symbol alphabet (3,969 bigrams)
      is estimated from the screen names of the TRAINING users of each protocol only (add-one
      smoothing); likelihood = geometric mean of the bigram probabilities of the screen name
      (screen names with < 2 characters get the mean log-probability of the training names).
  D-c random-forest settings other than the number of trees are not reported; sklearn defaults are
      used (no class weighting), random_state = run.
  D-d the paper's data-selection step (choosing training datasets) does not apply: one training set.
"""
from __future__ import annotations

import argparse
import json
import os
import string
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

ALPHABET = string.ascii_letters + string.digits + "_"   # 63 symbols -> 3,969 bigrams
AIDX = {c: i for i, c in enumerate(ALPHABET)}
PROBES = {"ref2022": pd.Timestamp("2022-01-01 00:00:00", tz="UTC"),
          "latestcreated": None}   # filled from data
STATIC = ["statuses_count", "followers_count", "friends_count", "favourites_count", "listed_count",
          "default_profile", "profile_use_background_image", "verified",
          "tweet_freq", "followers_growth_rate", "friends_growth_rate", "favourites_growth_rate",
          "listed_growth_rate", "followers_friends_ratio", "screen_name_length",
          "num_digits_in_screen_name", "name_length", "num_digits_in_name", "description_length"]
FEATURES = STATIC + ["screen_name_likelihood"]
OUTDIR = C.OUT / "baseline_yang2020"


def _b(s):
    return s.map({"True": 1.0, "False": 0.0}).astype(float)


def _len(s):
    return s.fillna("").map(len).astype(float)


def _digits(s):
    return s.fillna("").map(lambda t: sum(ch.isdigit() for ch in t)).astype(float)


def static_features(variant: str) -> pd.DataFrame:
    u = pd.read_parquet(C.CACHE / "users.parquet").sort_values("uidx")
    probe = PROBES[variant] if variant == "ref2022" else u.created_at.max()
    age_h = (probe - u.created_at).dt.total_seconds() / 3600.0
    # an account created exactly at the probe time would have age 0; guard with 1 hour minimum
    age_h = age_h.clip(lower=1.0)
    num = {k: pd.to_numeric(u[f"p_{k}"]).astype(float) for k in
           ("statuses_count", "followers_count", "friends_count", "favourites_count", "listed_count")}
    df = pd.DataFrame({"ID": u.ID.values})
    for k, v in num.items():
        df[k] = v.values
    df["default_profile"] = _b(u.p_default_profile).values
    df["profile_use_background_image"] = _b(u.p_profile_use_background_image).values
    df["verified"] = _b(u.p_verified).values
    df["tweet_freq"] = (num["statuses_count"] / age_h).values
    for k in ("followers", "friends", "favourites", "listed"):
        df[f"{k}_growth_rate"] = (num[f"{k}_count"] / age_h).values
    df["followers_friends_ratio"] = (num["followers_count"] / np.maximum(num["friends_count"], 1)).values
    df["screen_name_length"] = _len(u.p_screen_name).values
    df["num_digits_in_screen_name"] = _digits(u.p_screen_name).values
    df["name_length"] = _len(u.p_name).values
    df["num_digits_in_name"] = _digits(u.p_name).values
    df["description_length"] = _len(u.p_description).values
    df["screen_name"] = u.p_screen_name.fillna("").values
    df["probe_time"] = str(probe)
    assert np.isfinite(df[STATIC].to_numpy()).all()
    return df.set_index("ID")


class ScreenNameLikelihood:
    """Bigram model fitted on training screen names only (deviation D-b)."""

    def fit(self, names):
        cnt = np.ones((63, 63))                      # add-one smoothing
        for n in names:
            s = [AIDX[c] for c in n if c in AIDX]
            for a, b in zip(s[:-1], s[1:]):
                cnt[a, b] += 1
        self.logp = np.log(cnt / cnt.sum())
        vals = [self._raw(n) for n in names]
        vals = [v for v in vals if v is not None]
        self.fallback = float(np.mean(vals))
        return self

    def _raw(self, n):
        s = [AIDX[c] for c in n if c in AIDX]
        if len(s) < 2:
            return None
        return float(np.mean([self.logp[a, b] for a, b in zip(s[:-1], s[1:])]))

    def transform(self, names):
        out = []
        for n in names:
            v = self._raw(n)
            out.append(np.exp(self.fallback if v is None else v))   # geometric mean of bigram probs
        return np.array(out)


def matrices(feat: pd.DataFrame, train_ids, eval_ids):
    snl = ScreenNameLikelihood().fit(feat.loc[train_ids, "screen_name"].tolist())
    def X(ids):
        m = feat.loc[ids, STATIC].to_numpy(dtype=np.float64)
        return np.hstack([m, snl.transform(feat.loc[ids, "screen_name"].tolist())[:, None]])
    return X(train_ids), X(eval_ids)


def make_model(run: int, n_jobs: int = 4):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=100, random_state=run, n_jobs=n_jobs)


def run_pooled(protocols, runs, variants):
    from features import labels
    from splits import load_split
    from metrics import all_metrics
    rows = []
    for variant in variants:
        feat = static_features(variant)
        for prot in protocols:
            for run in runs:
                sp = load_split("all", f"random_{run}" if prot == "random" else prot)
                name = "random" if prot == "random" else prot
                p = OUTDIR / "preds" / f"{name}__YANG_{variant}__RF__run{run}.npz"
                if not p.exists():
                    Xtr, Xte = matrices(feat, sp["train"], sp["test"])
                    ytr, yte = labels(sp["train"]), labels(sp["test"])
                    t0 = time.time()
                    m = make_model(run, n_jobs=16).fit(Xtr, ytr)
                    prob = m.predict_proba(Xte)[:, 1]
                    pred = m.predict(Xte)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(p, ids=np.array(sp["test"]), y=yte, pred=pred, score=prob, prob=prob,
                             n_train=len(sp["train"]), n_seen=-1, fit_seconds=time.time() - t0)
                z = np.load(p)
                rows.append({"protocol": name, "config": f"YANG_{variant}", "clf": "RF", "run": run,
                             "n_train": int(z["n_train"]), **all_metrics(z["y"], z["pred"], z["score"], z["prob"])})
    df = pd.DataFrame(rows)
    df.to_csv(OUTDIR / "metrics_pooled.csv", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", nargs="+",
                    default=["random", "chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"])
    ap.add_argument("--variants", nargs="+", default=["ref2022", "latestcreated"])
    a = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    meta = {"features": FEATURES, "n_features": len(FEATURES), "source": "arXiv:1911.09179v1 Table 1",
            "classifier": "RandomForestClassifier(n_estimators=100, random_state=run), other params sklearn defaults",
            "variants": {v: str(static_features(v).probe_time.iloc[0]) for v in a.variants}}
    (OUTDIR / "baseline_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    df = run_pooled(a.protocols, C.RUNS, a.variants)
    print(df.groupby(["protocol", "config"])[["macro_f1", "accuracy", "bot_f1", "human_recall", "mcc"]].mean().round(4).to_string())
