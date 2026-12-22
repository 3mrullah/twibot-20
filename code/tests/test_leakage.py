"""Leakage and guard tests (plan Sec. 2.6, amendments 7.1).  Run:
    .env\\python.exe code\\tests\\test_leakage.py
Writes outputs/repro/leakage.json with one entry per check (pass/fail + details).
Plain script (pytest is not installed in the project environment); exit code 1 on any failure.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import config as C  # noqa: E402
import data_io  # noqa: E402

RESULTS = {}


def check(name):
    def deco(fn):
        try:
            det = fn()
            RESULTS[name] = {"pass": True, "details": det}
        except Exception as e:  # noqa: BLE001
            RESULTS[name] = {"pass": False, "details": f"{type(e).__name__}: {e}"}
        print(f"[{'PASS' if RESULTS[name]['pass'] else 'FAIL'}] {name}: {RESULTS[name]['details']}")
        return fn
    return deco


@check("1_ids_unique_within_and_across_files")
def _():
    u = pd.read_parquet(C.CACHE / "users.parquet")
    assert len(u) == 11826 and u.ID.nunique() == 11826
    per = {f: int(u[u.source == f].ID.nunique()) for f in C.LABELLED_FILES}
    return {"n": len(u), "unique": int(u.ID.nunique()), "per_file": per}


@check("2_no_id_in_train_and_test_of_any_split")
def _():
    det = {}
    for us in ("train_subset", "all", "official"):
        for f in sorted((C.CACHE / "splits" / us).glob("[!_]*.json")):
            sp = json.loads(f.read_text(encoding="utf-8"))
            parts = [p for p in ("train", "dev", "test") if p in sp]
            sets = {p: set(sp[p]) for p in parts}
            for i, a in enumerate(parts):
                assert len(sets[a]) == len(sp[a]), f"duplicate IDs in {f.name}:{a}"
                for b in parts[i + 1:]:
                    inter = sets[a] & sets[b]
                    assert not inter, f"{us}/{f.name}: {a}&{b} overlap {len(inter)}"
            det[f"{us}/{f.stem}"] = {p: len(sp[p]) for p in parts}
    return {"n_split_files": len(det)}


@check("3_support_neighbor_domain_never_read")
def _():
    hits = []
    pat = re.compile(r"support\.json|\[['\"](neighbor|domain)['\"]\]|\.get\(['\"](neighbor|domain)")
    for f in CODE.rglob("*.py"):
        # env_check.py is the pre-existing smoke test (streams 3 support records, writes nothing);
        # data_io.py / config.py define the guard itself.
        # neighbor_io.py is the round-2 explicit follow-list reader.
        if f.name in ("test_leakage.py", "env_check.py", "data_io.py", "config.py", "neighbor_io.py"):
            continue
        for ln, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                hits.append(f"{f.relative_to(CODE)}:{ln}")
    assert not hits, f"forbidden access patterns: {hits}"
    # round 2: only the edge-count probe and the GNN graph builder
    # may import the follow-list reader; no main-pipeline script may (explicit whitelist).
    NEIGHBOR_IO_WHITELIST = {"analysis/edge_probe.py", "gnn/graph.py"}
    importers = []
    for f in CODE.rglob("*.py"):
        if f.name in ("test_leakage.py", "neighbor_io.py"):
            continue
        if re.search(r"^\s*(import neighbor_io|from neighbor_io)", f.read_text(encoding="utf-8"), re.M):
            importers.append(str(f.relative_to(CODE)).replace("\\", "/"))
    importers = sorted(importers)
    assert set(importers) <= NEIGHBOR_IO_WHITELIST, f"neighbor_io imported by {importers}"
    nsrc = (CODE / "neighbor_io.py").read_text(encoding="utf-8") if (CODE / "neighbor_io.py").exists() else ""
    assert not nsrc or "data_io._check_path(name)" in nsrc, \
        "neighbor_io must route every path through data_io._check_path"
    try:
        data_io._check_path("support")
        raise AssertionError("support guard did not raise")
    except data_io.GuardError:
        pass
    recs = data_io.load_file("test")
    keys = set().union(*[r.keys() for r in recs])
    assert keys == set(C.ALLOWED_KEYS) | {"source"}, keys
    return {"code_hits": 0, "support_guard": "raises GuardError", "record_keys": sorted(keys),
            "neighbor_io_importers": importers}


@check("4_scaler_fitted_on_training_users_only")
def _():
    n_cells, n_bad = 0, 0
    per_root = {}
    for root in ("repro", "main_grid", "meanpool_grid", "age_ablation", "selection_regret"):
        if not (C.OUT / root).exists():
            continue
        k = 0
        for f in (C.OUT / root).rglob("preds/*.npz"):
            z = np.load(f)
            if int(z["n_seen"]) >= 0:
                n_cells += 1
                k += 1
                n_bad += int(int(z["n_seen"]) != int(z["n_train"]))
        per_root[root] = k
    dev = C.OUT / "official" / "dev_preds"
    if dev.exists():
        k = 0
        for f in dev.glob("*.npz"):
            z = np.load(f)
            if int(z["n_seen"]) >= 0:
                n_cells += 1
                k += 1
                n_bad += int(int(z["n_seen"]) != int(z["n_train"]) or int(z["n_train"]) != 8223)
        per_root["official/dev_preds"] = k
    assert n_bad == 0, f"{n_bad} scaled cells with n_samples_seen != n_train"
    return {"scaled_cells_checked": n_cells, "per_root": per_root, "mismatches": n_bad}


@check("5_chronological_boundaries")
def _():
    u = pd.read_parquet(C.CACHE / "users.parquet").set_index("ID")
    det = {}
    for us in ("train_subset", "all"):
        for name in ("chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"):
            sp = json.loads((C.CACHE / "splits" / us / f"{name}.json").read_text(encoding="utf-8"))
            a = u.loc[sp["train"], "created_at"].max()
            b = u.loc[sp["test"], "created_at"].min()
            assert a < b, f"{us}/{name}: max train {a} >= min test {b}"
            det[f"{us}/{name}"] = {"max_train": str(a), "min_test": str(b),
                                   "tie_moved": sp.get("tie_moved", 0)}
    # E10 scheme b (newest 1/8 as validation) and the subset relation of every E10 split
    for f in sorted((C.CACHE / "splits" / "all").glob("e10_*.json")):
        sp = json.loads(f.read_text(encoding="utf-8"))
        base = json.loads((C.CACHE / "splits" / "all" / f"{sp['base']}.json").read_text(encoding="utf-8"))
        assert set(sp["train"]) | set(sp["test"]) == set(base["train"]), f"{f.name}: not a partition of base train"
        assert not (set(sp["test"]) & set(base["test"])), f"{f.name}: validation overlaps base test"
        if f.stem.endswith("_b"):
            a = u.loc[sp["train"], "created_at"].max()
            b = u.loc[sp["test"], "created_at"].min()
            assert a < b, f"{f.name}: fit {a} >= validation {b}"
            det[f"all/{f.stem}"] = {"max_fit": str(a), "min_val": str(b), "tie_moved": sp.get("tie_moved", 0)}
        else:
            det[f"all/{f.stem}"] = "partition of base training set; disjoint from base test"
    return det


@check("6_official_test_guard")
def _():
    users = pd.read_parquet(C.CACHE / "users.parquet")
    tmp = Path(tempfile.mkdtemp())
    sel, hf = tmp / "selection.json", tmp / "selection.sha256"
    out = {}
    try:
        try:
            data_io.official_test_labels(users, sel, hf)
            raise AssertionError("no refusal without selection.json")
        except data_io.GuardError:
            out["missing"] = "refused"
        sel.write_text('{"cell": "F13__XGB"}', encoding="utf-8")
        hf.write_text(hashlib.sha256(sel.read_bytes()).hexdigest() + "  selection.json\n", encoding="utf-8")
        labs = data_io.official_test_labels(users, sel, hf)
        assert len(labs) == 1183
        out["frozen"] = f"released {len(labs)} labels"
        sel.write_text('{"cell": "F11__RF"}', encoding="utf-8")
        try:
            data_io.official_test_labels(users, sel, hf)
            raise AssertionError("no refusal after alteration")
        except data_io.GuardError:
            out["altered"] = "refused"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    real = C.OUT / "official" / "selection.json"
    out["real_selection_exists"] = real.exists()
    tdir = C.OUT / "official" / "test_preds"
    test_files = list(tdir.glob("*.npz")) if tdir.exists() else []
    out["official_test_predictions_exist"] = bool(test_files)
    assert not out["official_test_predictions_exist"] or data_io.selection_frozen()
    if real.exists():
        out["real_selection_hash_verified"] = data_io.selection_frozen()
        sel_t = real.stat().st_mtime
        if test_files:
            first = min(p.stat().st_mtime for p in test_files)
            out["first_test_prediction_after_selection_s"] = round(first - sel_t, 1)
            assert first > sel_t, "a test prediction file predates selection.json"
        # no dev-prediction file contains test users
        users_t = set(users[users.source == "test"].ID)
        for p in (C.OUT / "official" / "dev_preds").glob("*.npz"):
            z = np.load(p)
            for k in z.files:
                if k.endswith("__ids"):
                    assert not (set(z[k].tolist()) & users_t), f"{p.name} contains test users"
        out["dev_prediction_files_free_of_test_users"] = True
    return out


@check("7_official_protocol_uses_no_pooled_statistic")
def _():
    # Hyperparameters are constants in config.HP; run_grid refuses the official protocol.
    src = (CODE / "run_grid.py").read_text(encoding="utf-8")
    assert "official protocol must go through official.py" in src
    off = CODE / "official.py"
    det = {"hyperparameters": "fixed constants in config.HP (no tuning code exists)",
           "run_grid_refuses_official": True}
    if off.exists():
        s = off.read_text(encoding="utf-8")
        assert "outputs/repro" not in s and "main_grid" not in s, "official.py reads pooled outputs"
        det["official_py_reads_pooled_outputs"] = False
    else:
        det["official_py"] = "not yet written (Stage 5)"
    return det


@check("8_preregistration_hashes_unchanged")
def _():
    lines = (C.PREREG / "prereg_hashes.txt").read_text(encoding="utf-8").splitlines()
    det = {}
    for ln in lines:
        if ln.startswith("frozen"):
            det["frozen"] = ln
            continue
        h, name = ln.split()
        name = name.lstrip("*")
        got = hashlib.sha256((C.PREREG / name).read_bytes()).hexdigest()
        assert got == h, f"{name} changed"
        det[name] = "unchanged"
    return det


@check("9_frozen_encoders")
def _():
    s = (CODE / "embed_text.py").read_text(encoding="utf-8")
    assert ".eval()" in s and "inference_mode" in s and "backward" not in s and "optim" not in s
    n = (CODE / "extract_ner.py").read_text(encoding="utf-8")
    assert "spacy.load" in n and ".update(" not in n.replace("cnt[o].update", "") and "nlp.train" not in n
    return {"roberta": "eval + inference_mode, no optimizer", "spacy": "loaded as distributed, never updated"}


# ---------------------------------------------------------------- round 2, item B1: GNN checks
GNN_OUT = C.OUT / "gnn"
GNN_MODES = {"RGCN": "main", "NOGRAPH": "none", "RGCN_NOOWN": "noown", "DEGNULL_XGB": "main", "DEG_XGB": "main"}


def _gnn_modules():
    sys.path.insert(0, str(CODE / "gnn"))
    import graph as G  # noqa: E402
    return G


def _sha_ids(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


@check("10_gnn_design_frozen_before_results")
def _():
    if not (GNN_OUT / "design_frozen.json").exists():
        return "no GNN design (skipped)"
    want = (GNN_OUT / "design_hash.txt").read_text(encoding="utf-8").split()[0]
    got = hashlib.sha256((GNN_OUT / "design_frozen.json").read_bytes()).hexdigest()
    assert got == want, "design_frozen.json changed after hashing"
    t_design = (GNN_OUT / "design_hash.txt").stat().st_mtime
    preds = list((GNN_OUT / "preds").glob("*.npz")) + list((GNN_OUT / "official" / "preds").glob("*.npz"))
    first = min(p.stat().st_mtime for p in preds) if preds else None
    assert first is None or first > t_design, "a GNN prediction file predates the frozen design"
    return {"design_sha256": got, "first_prediction_after_design_s": None if first is None else round(first - t_design, 1),
            "n_prediction_files": len(preds)}


@check("11_gnn_training_graph_has_no_test_node_edge_or_label")
def _():
    G = _gnn_modules()
    from splits import load_split
    E = G.edges()
    n_files, gcache, det = 0, {}, {}
    for f in sorted((GNN_OUT / "preds").glob("*.npz")):
        split, model, run = f.stem.split("__")
        sp = load_split("all", split)
        T, te = list(sp["train"]), list(sp["test"])
        Ts, tes = set(T), set(te)
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        assert list(z["ids"]) == te, f"{f.name}: evaluated IDs differ from split test"
        assert str(z["train_ids_sha"]) == _sha_ids(T), f"{f.name}: training node set differs from split train"
        assert int(z["n_test_in_train_graph"]) == 0 and meta["n_train_nodes"] == len(T)
        fit = set(z["fit_ids"].tolist())
        assert fit <= Ts and not (fit & tes), f"{f.name}: loss labels include non-training accounts"
        assert meta["n_loss_labels"] == len(fit)
        key = (split, GNN_MODES[model])
        if key not in gcache:
            g = G.subgraph(T, GNN_MODES[model])
            src_ids = {T[k] for k in g["directed_src"]} | {T[k] for k in g["directed_dst"]}
            assert src_ids <= Ts and not (src_ids & tes)
            both_train = int((E.src.isin(Ts) & E.dst.isin(Ts)).sum())
            touch_test = int((E.src.isin(tes) | E.dst.isin(tes)).sum())
            assert g["n_directed_edges"] == both_train, "training graph is not exactly the train-train edges"
            gcache[key] = (g["hash"], both_train, touch_test)
        assert meta["train_graph_hash"] == gcache[key][0], f"{f.name}: training graph differs from train-only rebuild"
        det[split] = {"train_train_edges_in_training_graph": gcache[key][1],
                      "edges_touching_test_excluded_from_training": gcache[key][2]}
        n_files += 1
    off = sorted((GNN_OUT / "official" / "preds").glob("*.npz"))
    if off:
        so = load_split("official", "official")
        for f in off:
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            assert str(z["train_ids_sha"]) == _sha_ids(so["train"])
            assert int(z["n_test_in_train_graph"]) == 0 and int(z["n_dev_in_train_graph"]) == 0
            assert not any(k.startswith("test__y") for k in z.files), f"{f.name} stores official-test labels"
            assert list(z["test__ids"]) == list(so["test"])
            model = f.stem.split("__")[0]
            assert meta["train_graph_hash"] == G.subgraph(list(so["train"]), GNN_MODES[model])["hash"]
            n_files += 1
    return {"files_checked": n_files, "official_files": len(off), "per_split": det}


@check("12_gnn_predictions_invariant_to_test_labels")
def _():
    """Functional test: refit (3 epochs) with two different random test-label vectors; predictions of the
    test accounts must be bit-identical. Also run the official fit path with a label function that
    raises on any official-test ID."""
    G = _gnn_modules()
    import train as TR
    from splits import load_split
    tmp = Path(tempfile.mkdtemp())
    real_labels, real_preds, real_off, real_hp = TR.labels, TR.PREDS, TR.OFF, dict(TR.HP)
    out = {}
    try:
        TR.HP["max_epochs"] = 3
        sp = load_split("all", "rolling_1")
        te = set(sp["test"])
        res = []
        for k, rng_seed in enumerate((1, 2)):
            rng = np.random.default_rng(rng_seed)

            def fake(ids, _rng=rng):
                y = real_labels(ids)
                m = np.array([i in te for i in ids])
                y = y.copy()
                y[m] = _rng.integers(0, 2, m.sum())
                return y
            TR.labels = fake
            TR.PREDS = tmp / f"p{k}"
            for model in ("RGCN", "RGCN_NOOWN", "DEGNULL_XGB"):
                TR.pooled_one("rolling_1", model, 0)
            res.append({m: np.load(TR.PREDS / f"rolling_1__{m}__run0.npz") for m in ("RGCN", "RGCN_NOOWN", "DEGNULL_XGB")})
        for m in res[0]:
            assert (res[0][m]["y"] != res[1][m]["y"]).any(), "test labels were not altered"
            assert np.array_equal(res[0][m]["pred"], res[1][m]["pred"]) and \
                np.array_equal(res[0][m]["prob"], res[1][m]["prob"]), f"{m}: predictions depend on test labels"
        out["pooled_rolling_1"] = "predictions identical under two random test-label vectors (RGCN, RGCN_NOOWN, DEGNULL_XGB)"
        so = load_split("official", "official")
        ote = set(so["test"])

        def guard(ids):
            assert not (set(ids) & ote), "official fit requested official-test labels"
            return real_labels(ids)
        TR.labels = guard
        TR.OFF = tmp / "off"
        real_nets, real_xgbs, real_runs = TR.NETS, TR.XGBS, TR.C.RUNS
        try:
            TR.NETS, TR.XGBS = {"RGCN": "main"}, ("DEGNULL_XGB",)
            TR.C.RUNS = (0,)
            TR.HP["max_epochs"] = 2
            TR.official_fit()
        finally:
            TR.NETS, TR.XGBS, TR.C.RUNS = real_nets, real_xgbs, real_runs
        out["official_fit"] = "ran with a label function that refuses official-test IDs"
    finally:
        TR.labels, TR.PREDS, TR.OFF = real_labels, real_preds, real_off
        TR.HP.clear()
        TR.HP.update(real_hp)
        shutil.rmtree(tmp, ignore_errors=True)
    return out


@check("13_gnn_official_test_labels_touched_once_after_freeze")
def _():
    off = GNN_OUT / "official"
    fz = off / "official_freeze.json"
    log = off / "test_label_access.log"
    if not fz.exists():
        assert not log.exists(), "official-test labels accessed before the freeze file existed"
        return "official GNN predictions not frozen yet; no label access logged"
    frz = json.loads(fz.read_text(encoding="utf-8"))
    for name, h in frz["files"].items():
        assert hashlib.sha256((off / "preds" / name).read_bytes()).hexdigest() == h, f"{name} changed after freeze"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    if lines:
        from datetime import datetime
        t_access = datetime.fromisoformat(lines[0].split()[0])
        t_freeze = datetime.fromisoformat(frz["written_utc"])
        assert t_access > t_freeze, "label access before freeze"
    assert len(lines) <= 1, f"official-test labels requested {len(lines)} times"
    return {"frozen_files": len(frz["files"]), "label_accesses": len(lines), "freeze_utc": frz["written_utc"],
            "access_utc": lines[0].split()[0] if lines else None}


# ---------------------------------------------------------------- longer-training sensitivity run (addendum)
LC_OUT = C.OUT / "gnn_longcap"


@check("14_longcap_addendum_frozen_before_results")
def _():
    if not (LC_OUT / "design_addendum.json").exists():
        return "no longer-training addendum (skipped)"
    hl = (LC_OUT / "design_addendum_hash.txt").read_text(encoding="utf-8").split()
    got = hashlib.sha256((LC_OUT / "design_addendum.json").read_bytes()).hexdigest()
    assert got == hl[0], "design_addendum.json changed after hashing"
    parent = hashlib.sha256((GNN_OUT / "design_frozen.json").read_bytes()).hexdigest()
    assert parent == (GNN_OUT / "design_hash.txt").read_text(encoding="utf-8").split()[0], "parent design changed"
    t_add = (LC_OUT / "design_addendum_hash.txt").stat().st_mtime
    preds = list((LC_OUT / "preds").glob("*.npz")) + list((LC_OUT / "official" / "preds").glob("*.npz"))
    first = min(p.stat().st_mtime for p in preds) if preds else None
    assert first is None or first > t_add, "a longer-training prediction file predates the addendum"
    src = (CODE / "gnn" / "train_longcap.py").read_text(encoding="utf-8")
    assert "CAP = 1000" in src and got in src, "train_longcap.py does not pin the hashed addendum / cap"
    return {"addendum_sha256": got, "parent_design_sha256": parent,
            "first_prediction_after_addendum_s": None if first is None else round(first - t_add, 1),
            "n_prediction_files": len(preds)}


@check("15_longcap_training_graph_has_no_test_node_edge_or_label")
def _():
    G = _gnn_modules()
    from splits import load_split
    E = G.edges()
    n, gcache = 0, {}
    for f in sorted((LC_OUT / "preds").glob("*.npz")):
        split, model, run = f.stem.split("__")
        sp = load_split("all", split)
        T, te = list(sp["train"]), list(sp["test"])
        Ts, tes = set(T), set(te)
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        assert list(z["ids"]) == te and str(z["train_ids_sha"]) == _sha_ids(T)
        assert int(z["n_test_in_train_graph"]) == 0 and meta["n_train_nodes"] == len(T)
        fit = set(z["fit_ids"].tolist())
        assert fit <= Ts and not (fit & tes) and meta["n_loss_labels"] == len(fit)
        assert meta["epochs_run"] <= 1000
        key = (split, GNN_MODES[model])
        if key not in gcache:
            g = G.subgraph(T, GNN_MODES[model])
            assert g["n_directed_edges"] == int((E.src.isin(Ts) & E.dst.isin(Ts)).sum())
            gcache[key] = g["hash"]
        assert meta["train_graph_hash"] == gcache[key]
        n += 1
    off = sorted((LC_OUT / "official" / "preds").glob("*.npz"))
    if off:
        so = load_split("official", "official")
        for f in off:
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            assert str(z["train_ids_sha"]) == _sha_ids(so["train"])
            assert int(z["n_test_in_train_graph"]) == 0 and int(z["n_dev_in_train_graph"]) == 0
            assert not any(k.startswith("test__y") for k in z.files), f"{f.name} stores official-test labels"
            assert meta["train_graph_hash"] == G.subgraph(list(so["train"]), GNN_MODES[f.stem.split("__")[0]])["hash"]
            n += 1
    return {"files_checked": n, "official_files": len(off)}


@check("16_longcap_official_test_labels_touched_once_after_freeze")
def _():
    off = LC_OUT / "official"
    fz, log = off / "official_freeze.json", off / "test_label_access.log"
    if not fz.exists():
        assert not log.exists(), "longer-training official-test labels accessed before the freeze"
        return "not frozen yet; no label access logged"
    frz = json.loads(fz.read_text(encoding="utf-8"))
    for name, h in frz["files"].items():
        assert hashlib.sha256((off / "preds" / name).read_bytes()).hexdigest() == h, f"{name} changed after freeze"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    from datetime import datetime
    if lines:
        assert datetime.fromisoformat(lines[0].split()[0]) > datetime.fromisoformat(frz["written_utc"])
    assert len(lines) <= 1, f"longer-training official-test labels requested {len(lines)} times"
    parent = (GNN_OUT / "official" / "test_label_access.log").read_text(encoding="utf-8").splitlines()
    assert len(parent) == 1, "the 200-epoch official access log changed"
    return {"frozen_files": len(frz["files"]), "label_accesses": len(lines), "freeze_utc": frz["written_utc"],
            "access_utc": lines[0].split()[0] if lines else None, "parent_label_accesses": len(parent)}


if __name__ == "__main__":
    (C.OUT / "repro").mkdir(parents=True, exist_ok=True)
    ok = all(r["pass"] for r in RESULTS.values())
    # optional: --out <file name under outputs/repro/> (round 2 writes leakage_round2.json)
    out_name = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "leakage.json"
    with open(C.OUT / "repro" / out_name, "w", encoding="utf-8") as fh:
        json.dump({"all_pass": ok, "checks": RESULTS}, fh, indent=2, default=str)
    print("ALL PASS" if ok else "FAILURES")
    sys.exit(0 if ok else 1)
