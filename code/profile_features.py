"""E0 step 4: profile (Metadata / Activity) features for all 11,826 labelled accounts.

Primary definitions (paper Sec. 3.5, Table 3):
  log_followers, log_friends, log_listed, log_statuses = log(1 + count)
  verified, protected = 0/1
  age_days = (2022-01-01 UTC - created_at) in days (float, seconds / 86400)
  ff_ratio = followers / (friends + 1)   (raw, not logged)
Alternative variants kept for the E1 ambiguity check: age_days_int (whole days).
Writes outputs/cache/profile.parquet (ID-keyed, users.parquet order).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


def _num(s):
    return pd.to_numeric(s, errors="raise").astype(float)


def _bool(s):
    m = {"True": 1.0, "False": 0.0}
    out = s.map(m)
    if out.isna().any():
        raise ValueError(f"unexpected boolean values: {s[out.isna()].unique()[:5]}")
    return out


def build(users: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame({"ID": users.ID.values})
    fol = _num(users.p_followers_count).values
    fri = _num(users.p_friends_count).values
    lis = _num(users.p_listed_count).values
    sta = _num(users.p_statuses_count).values
    df["log_followers"] = np.log1p(fol)
    df["log_friends"] = np.log1p(fri)
    df["log_listed"] = np.log1p(lis)
    df["verified"] = _bool(users.p_verified).values
    df["protected"] = _bool(users.p_protected).values
    delta = (pd.Timestamp(C.AGE_REF_DATE) - users.created_at)
    df["age_days"] = (delta.dt.total_seconds() / 86400.0).values
    df["age_days_int"] = delta.dt.days.values.astype(float)
    df["log_statuses"] = np.log1p(sta)
    df["ff_ratio"] = fol / (fri + 1.0)
    # raw counts kept for later rate / baseline features (E6, E12)
    df["followers"] = fol
    df["friends"] = fri
    df["listed"] = lis
    df["statuses"] = sta
    df["favourites"] = _num(users.p_favourites_count).values
    return df


def main():
    users = pd.read_parquet(C.CACHE / "users.parquet").sort_values("uidx")
    df = build(users)
    assert np.isfinite(df.drop(columns=["ID"]).to_numpy()).all()
    df.to_parquet(C.CACHE / "profile.parquet", index=False)
    print(df.describe().T.to_string())


if __name__ == "__main__":
    main()
