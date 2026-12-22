"""E0 step 3: NER counts with frozen spaCy en_core_web_sm (tagger, parser, lemmatizer disabled).

First min(n_u, 50) tweets of each tweet-bearing user (stored order, stripped), each tweet a doc.
Writes outputs/cache/ner.parquet with, per user: n_processed, counts of every spaCy label
(cnt_<LABEL>), and the paper's five features in two variants of 'total':
  ner_total_3   = PERSON + ORG + (GPE + LOC)
  ner_total_all = all detected entities (any label)
  ner_density_3 / ner_density_all = total / n_processed
Resumable via shards in outputs/cache/_ner_shards/.
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

LABELS = ["PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW",
          "LANGUAGE", "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"]


def main(n_process=12):
    import spacy
    nlp = spacy.load(C.SPACY_MODEL, disable=["tagger", "parser", "lemmatizer"])
    print("pipeline:", nlp.pipe_names, flush=True)
    users = pd.read_parquet(C.CACHE / "users.parquet")
    users = users[~users.tweetless].sort_values("uidx")
    tw = pd.read_parquet(C.CACHE / "tweets.parquet", columns=["ID", "pos", "text"])
    tw = tw[tw.pos < C.NER_MAX_TWEETS]
    groups = tw.sort_values(["ID", "pos"]).groupby("ID", sort=False)["text"].apply(list)
    ids = users.ID.tolist()
    d = C.CACHE / "_ner_shards"
    d.mkdir(exist_ok=True)
    S = 1000
    t0 = time.time()
    parts = []
    for s in range(0, len(ids), S):
        f = d / f"{s:06d}.parquet"
        if not f.exists():
            chunk = ids[s:s + S]
            texts, owner = [], []
            for i in chunk:
                ts = groups[i][:C.NER_MAX_TWEETS]
                texts.extend(ts)
                owner.extend([i] * len(ts))
            cnt = {i: Counter() for i in chunk}
            nproc = Counter(owner)
            for doc, o in zip(nlp.pipe(texts, batch_size=256, n_process=n_process), owner):
                cnt[o].update(e.label_ for e in doc.ents)
            rows = []
            for i in chunk:
                r = {"ID": i, "n_processed": nproc[i]}
                for lab in LABELS:
                    r["cnt_" + lab] = cnt[i].get(lab, 0)
                r["cnt_OTHER"] = sum(v for k, v in cnt[i].items() if k not in LABELS)
                rows.append(r)
            pd.DataFrame(rows).to_parquet(f, index=False)
            print(f"ner: {s + len(chunk)}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
        parts.append(pd.read_parquet(f))
    df = pd.concat(parts, ignore_index=True)
    df["ner_per"] = df.cnt_PERSON
    df["ner_org"] = df.cnt_ORG
    df["ner_loc"] = df.cnt_GPE + df.cnt_LOC
    df["ner_total_3"] = df.ner_per + df.ner_org + df.ner_loc
    df["ner_total_all"] = df[[c for c in df.columns if c.startswith("cnt_")]].sum(axis=1)
    df["ner_density_3"] = df.ner_total_3 / df.n_processed
    df["ner_density_all"] = df.ner_total_all / df.n_processed
    df.to_parquet(C.CACHE / "ner.parquet", index=False)
    print("saved ner.parquet", df.shape, flush=True)


if __name__ == "__main__":
    main()
