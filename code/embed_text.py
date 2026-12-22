"""E0 step 2: frozen RoBERTa-base text representations (GPU), resumable.

--mode concat  : per user, stripped tweets joined by the separator variant, truncated to 512
                 tokens, final-layer <s> state -> outputs/cache/text_concat_<variant>.npy
--mode pertweet: every stripped tweet encoded separately (max 512 tokens), <s> state;
                 per-tweet vectors stored as float16 shards (outputs/cache/tweet_emb/) and the
                 per-user mean (computed in float32 from the float32 vectors) written to
                 outputs/cache/text_meanpool.npy
Row order of every array = tweet-bearing users in users.parquet order (uidx ascending);
outputs/cache/text_ids.txt lists the IDs.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

SEPS = {"space": " ", "newline": "\n", "none": "",
        # E1 ambiguity variants on the unstripped stored tweets, whole string stripped afterwards
        "raw_space": " ", "raw_none": ""}


def load_model():
    from transformers import AutoModel, AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(C.ROBERTA)
    model = AutoModel.from_pretrained(C.ROBERTA).cuda().eval()
    return tok, model


@torch.inference_mode()
def encode(texts, tok, model, max_tokens_per_batch=65536, max_bs=512):
    """Encode texts (any order); returns float32 array in input order. Length-sorted batching."""
    enc = tok(texts, truncation=True, max_length=C.MAX_LEN, add_special_tokens=True)
    ids = enc["input_ids"]
    lens = np.array([len(x) for x in ids])
    order = np.argsort(-lens, kind="stable")
    out = np.zeros((len(texts), 768), dtype=np.float32)
    i = 0
    pad = tok.pad_token_id
    while i < len(order):
        L = lens[order[i]]
        bs = max(1, min(max_bs, max_tokens_per_batch // max(L, 1)))
        idx = order[i:i + bs]
        batch = np.full((len(idx), L), pad, dtype=np.int64)
        mask = np.zeros((len(idx), L), dtype=np.int64)
        for k, j in enumerate(idx):
            batch[k, :lens[j]] = ids[j]
            mask[k, :lens[j]] = 1
        b = torch.from_numpy(batch).cuda()
        m = torch.from_numpy(mask).cuda()
        h = model(input_ids=b, attention_mask=m).last_hidden_state[:, 0]
        out[idx] = h.float().cpu().numpy()
        i += bs
    return out, lens


def tweet_bearing_users():
    u = pd.read_parquet(C.CACHE / "users.parquet")
    u = u[~u.tweetless].sort_values("uidx")
    return u


def run_concat(variant: str):
    sep = SEPS[variant]
    out_path = C.CACHE / f"text_concat_{variant}.npy"
    if out_path.exists():
        print("exists:", out_path)
        return
    users = tweet_bearing_users()
    col = "raw" if variant.startswith("raw_") else "text"
    tw = pd.read_parquet(C.CACHE / "tweets.parquet", columns=["ID", "pos", col])
    groups = tw.sort_values(["ID", "pos"]).groupby("ID", sort=False)[col].apply(list)
    texts = [sep.join(groups[i]) for i in users.ID]
    if col == "raw":
        texts = [t.strip() for t in texts]
    tok, model = load_model()
    t0 = time.time()
    shard_dir = C.CACHE / f"_concat_{variant}_shards"
    shard_dir.mkdir(exist_ok=True)
    S = 1000
    parts, ntok = [], []
    for s in range(0, len(texts), S):
        f = shard_dir / f"{s:06d}.npz"
        if not f.exists():
            X, lens = encode(texts[s:s + S], tok, model, max_tokens_per_batch=32768, max_bs=64)
            np.savez(f, X=X, lens=lens)
            print(f"concat {variant}: {s + len(X)}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
        z = np.load(f)
        parts.append(z["X"])
        ntok.append(z["lens"])
    X = np.concatenate(parts)
    np.save(out_path, X)
    np.save(C.CACHE / f"text_concat_{variant}_ntokens.npy", np.concatenate(ntok))
    (C.CACHE / "text_ids.txt").write_text("\n".join(users.ID), encoding="utf-8")
    print("saved", out_path, X.shape)


def run_pertweet():
    out_path = C.CACHE / "text_meanpool.npy"
    if out_path.exists():
        print("exists:", out_path)
        return
    users = tweet_bearing_users()
    tw = pd.read_parquet(C.CACHE / "tweets.parquet", columns=["ID", "pos", "text"])
    pos_of = {i: k for k, i in enumerate(users.ID)}
    tw["u"] = tw.ID.map(pos_of)
    tw = tw.sort_values(["u", "pos"]).reset_index(drop=True)
    tw[["ID", "pos"]].to_parquet(C.CACHE / "tweet_emb_index.parquet", index=False)
    d = C.CACHE / "tweet_emb"
    d.mkdir(exist_ok=True)
    tok, model = load_model()
    US = 250   # users per shard
    t0 = time.time()
    n_users = len(users)
    means = np.zeros((n_users, 768), dtype=np.float32)
    u_arr = tw["u"].to_numpy()
    starts = np.searchsorted(u_arr, np.arange(n_users + 1))
    for s in range(0, n_users, US):
        e = min(s + US, n_users)
        f = d / f"shard_{s:06d}.npz"
        if not f.exists():
            a, b = starts[s], starts[e]
            texts = tw["text"].iloc[a:b].tolist()
            X, lens = encode(texts, tok, model)
            um = np.zeros((e - s, 768), dtype=np.float32)
            for k in range(s, e):
                um[k - s] = X[starts[k] - a:starts[k + 1] - a].mean(axis=0)
            np.savez(f, X16=X.astype(np.float16), means=um, lens=lens.astype(np.int16))
            print(f"pertweet: users {e}/{n_users}, tweets {b} ({time.time() - t0:.0f}s)", flush=True)
        means[s:e] = np.load(f)["means"]
    np.save(out_path, means)
    print("saved", out_path, means.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["concat", "pertweet"], required=True)
    ap.add_argument("--variant", default="space", choices=list(SEPS))
    a = ap.parse_args()
    if a.mode == "concat":
        run_concat(a.variant)
    else:
        run_pertweet()
