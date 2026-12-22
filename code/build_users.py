"""E0 step 1: users, tweets, exclusions and dataset statistics for all labelled accounts.

Outputs (outputs/cache/):
  users.parquet       one row per labelled account (11,826), canonical order train, dev, test
  tweets.parquet      one row per tweet of tweet-bearing accounts (ID, pos, text stripped, raw)
  exclusions.csv      tweetless accounts with file and class
  dataset_stats.json  counts, class counts, tweetless per file/class, tweets per user, ID checks,
                      creation-date ranges, share of each file in the newest pooled quintile
Run:  .env\\python.exe code\\build_users.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C  # noqa: E402
from data_io import clean, load_all, parse_created  # noqa: E402

PROFILE_FIELDS = ["followers_count", "friends_count", "listed_count", "statuses_count",
                  "favourites_count", "verified", "protected", "created_at", "screen_name",
                  "name", "description", "default_profile", "default_profile_image",
                  "geo_enabled", "profile_use_background_image", "url", "location"]


def main():
    C.CACHE.mkdir(parents=True, exist_ok=True)
    recs = load_all()
    rows, trows = [], []
    for i, r in enumerate(recs):
        p = r["profile"] or {}
        tw = r["tweet"]
        row = {"uidx": i, "ID": str(r["ID"]).strip(), "source": r["source"],
               "label": int(str(r["label"]).strip()),
               "n_tweets": 0 if not tw else len(tw), "tweetless": not tw}
        for f in PROFILE_FIELDS:
            row["p_" + f] = clean(p.get(f))
        row["created_at"] = parse_created(p["created_at"])
        rows.append(row)
        if tw:
            for j, t in enumerate(tw):
                trows.append((row["ID"], j, t.strip(), t))
    users = pd.DataFrame(rows)
    users["created_at"] = pd.to_datetime(users["created_at"], utc=True)
    tweets = pd.DataFrame(trows, columns=["ID", "pos", "text", "raw"])

    users.to_parquet(C.CACHE / "users.parquet", index=False)
    tweets.to_parquet(C.CACHE / "tweets.parquet", index=False)
    ex = users[users.tweetless][["ID", "source", "label", "created_at"]]
    ex.to_csv(C.CACHE / "exclusions.csv", index=False)

    # ---------------- statistics
    st = {"files": {}, "pooled": {}}
    for f in C.LABELLED_FILES + ("pooled",):
        u = users if f == "pooled" else users[users.source == f]
        kept = u[~u.tweetless]
        nt = kept["n_tweets"]
        st["files" if f != "pooled" else "pooled"][f] = {
            "n_accounts": int(len(u)), "bots": int(u.label.sum()), "humans": int((u.label == 0).sum()),
            "tweetless": int(u.tweetless.sum()), "tweetless_bots": int(u[u.tweetless].label.sum()),
            "tweetless_humans": int((u[u.tweetless].label == 0).sum()),
            "kept": int(len(kept)), "kept_bots": int(kept.label.sum()),
            "kept_humans": int((kept.label == 0).sum()),
            "bot_share_all": float(u.label.mean()), "bot_share_kept": float(kept.label.mean()),
            "tweets_total": int(nt.sum()), "tweets_per_user_min": int(nt.min()),
            "tweets_per_user_max": int(nt.max()), "tweets_per_user_mean": float(nt.mean()),
            "tweets_per_user_median": float(nt.median()),
            "created_min": str(kept.created_at.min()), "created_max": str(kept.created_at.max()),
        }
    st = {"per_file": st["files"], "pooled": st["pooled"]["pooled"]}
    ids = users["ID"]
    st["id_checks"] = {
        "n_ids": int(len(ids)), "n_unique": int(ids.nunique()),
        "dup_within_file": {f: int(users[users.source == f].ID.duplicated().sum()) for f in C.LABELLED_FILES},
        "overlap_train_dev": int(len(set(users[users.source == "train"].ID) & set(users[users.source == "dev"].ID))),
        "overlap_train_test": int(len(set(users[users.source == "train"].ID) & set(users[users.source == "test"].ID))),
        "overlap_dev_test": int(len(set(users[users.source == "dev"].ID) & set(users[users.source == "test"].ID))),
    }
    kept = users[~users.tweetless].sort_values(["created_at", "uidx"], kind="mergesort")
    q = int(np.floor(0.8 * len(kept)))
    newest = set(kept.iloc[q:].ID)
    st["newest_pooled_quintile_share"] = {
        f: float(users[(users.source == f) & ~users.tweetless].ID.isin(newest).mean())
        for f in C.LABELLED_FILES}
    st["newest_pooled_quintile_note"] = ("share of each file's tweet-bearing accounts that fall in the "
                                         "newest 20% (by creation date) of the pooled tweet-bearing accounts")
    st["created_at_ties_total"] = int(kept.created_at.duplicated(keep=False).sum())
    with open(C.CACHE / "dataset_stats.json", "w", encoding="utf-8") as fh:
        json.dump(st, fh, indent=2)
    print(json.dumps(st, indent=2))


if __name__ == "__main__":
    main()
