"""Writes outputs/cache/manifest.json: SHA-256 of every cache file, library versions, GPU,
RoBERTa revision, spaCy model version, creation times. Run after the caches are complete."""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from data_io import sha256_file  # noqa: E402


def main():
    import numpy, pandas, scipy, sklearn, spacy, torch, transformers, xgboost
    files = {}
    for p in sorted(C.CACHE.rglob("*")):
        if p.is_file() and not any(part.startswith("_") for part in p.relative_to(C.CACHE).parts) \
                and "tweet_emb" not in p.parts:
            files[str(p.relative_to(C.CACHE)).replace("\\", "/")] = {
                "sha256": sha256_file(p), "bytes": p.stat().st_size,
                "mtime": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()}
    shards = sorted((C.CACHE / "tweet_emb").glob("*.npz"))
    rev = None
    try:
        from huggingface_hub import scan_cache_dir
        for repo in scan_cache_dir().repos:
            if repo.repo_id == C.ROBERTA:
                rev = [r.commit_hash for r in repo.revisions]
    except Exception as e:  # noqa: BLE001
        rev = f"unavailable: {e}"
    nlp_meta = spacy.load(C.SPACY_MODEL).meta
    man = {
        "created": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "versions": {m.__name__: m.__version__ for m in (numpy, pandas, scipy, sklearn, spacy, torch,
                                                          transformers, xgboost)},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
        "roberta": {"name": C.ROBERTA, "revisions_in_cache": rev, "precision": "float32",
                    "max_len": C.MAX_LEN, "representation": "final-layer hidden state at <s>"},
        "spacy_model": {"name": C.SPACY_MODEL, "version": nlp_meta.get("version"),
                        "disabled": ["tagger", "parser", "lemmatizer"]},
        "age_reference_date": C.AGE_REF_DATE.isoformat(),
        "data_files_sha256": {f: sha256_file(C.DATA / f"{f}.json") for f in C.LABELLED_FILES},
        "files": files,
        "tweet_emb_shards": {"n": len(shards), "bytes": sum(p.stat().st_size for p in shards),
                             "dtype": "float16", "index": "tweet_emb_index.parquet"},
    }
    with open(C.CACHE / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=2)
    print(json.dumps({k: v for k, v in man.items() if k != "files"}, indent=2))
    print(len(files), "files hashed")


if __name__ == "__main__":
    main()
