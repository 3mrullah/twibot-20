"""Round 2, task 1: edge-count probe of the labelled-only follow graph.

Reads the follow lists of the 11,826 labelled accounts through code/neighbor_io.py (train/dev/test
only; the 5 GB support file is never opened). No model is trained.

Direction convention
  following(u) = accounts u follows      -> directed edge u -> v
  follower(u)  = accounts that follow u  -> directed edge v -> u
A labelled->labelled edge is one whose both endpoints are among the 11,826 labelled accounts.
"union" = set of distinct directed (src, dst) pairs obtained from both lists; "undirected" = set of
distinct unordered pairs {u, v}. Self-loops are counted separately and excluded from the graph.
Endpoints outside the labelled set are reported as "non-labelled (support or unknown)": the probe
does not read the support file, so it cannot tell whether such an ID is a support node.

Outputs (outputs/graph_probe/):
  probe_summary.json      counts, endpoint classes, labelled edges, degree summary, components,
                          label mixing
  split_edges.csv         per protocol: train-train / train-test / test-test / other edges, and the
                          share of test accounts with >= 1 labelled neighbour in train
  degree_labelled.csv     per labelled account: file, analysis-set flag, label, out/in/undirected degree
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import neighbor_io  # noqa: E402
from splits import load_split  # noqa: E402

OUT = C.OUT / "graph_probe"


def dsum(a):
    a = np.asarray(a, dtype=float)
    return {"n": int(len(a)), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "min": float(a.min()), "p25": float(np.percentile(a, 25)), "median": float(np.median(a)),
            "p75": float(np.percentile(a, 75)), "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max()),
            "n_zero": int((a == 0).sum()), "n_ge1": int((a >= 1).sum()), "n_ge5": int((a >= 5).sum())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    users = pd.read_parquet(C.CACHE / "users.parquet").sort_values("uidx")
    L = set(users.ID)
    A = set(users.loc[~users.tweetless, "ID"])
    assert len(L) == 11826 and len(A) == 11746
    lab = dict(zip(users.ID, users.label))
    src = dict(zip(users.ID, users.source))

    nb = neighbor_io.read_all()
    S = {"inputs": {"files": ["data/train.json", "data/dev.json", "data/test.json"],
                    "support_json_read": False, "reader": "code/neighbor_io.py"}}

    # ---- 1. coverage of the field
    cov = {}
    for f, d in nb.items():
        vals = list(d.values())
        nonnull = [v for v in vals if v is not None]
        cov[f] = {"accounts": len(vals), "neighbor_nonnull": len(nonnull),
                  "neighbor_null": len(vals) - len(nonnull),
                  "nonnull_but_both_lists_empty": sum(1 for v in nonnull if not v["following"] and not v["follower"]),
                  "following_len": dsum([len(v["following"]) for v in nonnull]) if nonnull else None,
                  "follower_len": dsum([len(v["follower"]) for v in nonnull]) if nonnull else None}
    allrec = {i: v for d in nb.values() for i, v in d.items()}
    assert set(allrec) == L, "IDs in files differ from users.parquet"
    nonnull_ids = [i for i, v in allrec.items() if v is not None]
    cov["all"] = {"accounts": len(allrec), "neighbor_nonnull": len(nonnull_ids),
                  "neighbor_null": len(allrec) - len(nonnull_ids),
                  "neighbor_nonnull_in_analysis_set": sum(1 for i in nonnull_ids if i in A),
                  "neighbor_nonnull_by_label": {"bot": sum(1 for i in nonnull_ids if lab[i] == 1),
                                                "human": sum(1 for i in nonnull_ids if lab[i] == 0)},
                  "neighbor_null_by_label": {"bot": sum(1 for i, v in allrec.items() if v is None and lab[i] == 1),
                                             "human": sum(1 for i, v in allrec.items() if v is None and lab[i] == 0)}}
    S["coverage"] = cov

    # ---- 2. entries and endpoint classes
    ent = {}
    for k in ("following", "follower"):
        lst = [(u, v) for u in nonnull_ids for v in allrec[u][k]]
        endpoints = [v for _, v in lst]
        uniq = set(endpoints)
        ent[k] = {"entries_total": len(lst),
                  "entries_distinct_pairs": len(set(lst)),
                  "distinct_endpoint_ids": len(uniq),
                  "entries_to_labelled_11826": sum(1 for v in endpoints if v in L),
                  "entries_to_analysis_set_11746": sum(1 for v in endpoints if v in A),
                  "entries_to_nonlabelled_support_or_unknown": sum(1 for v in endpoints if v not in L),
                  "distinct_endpoints_labelled": len(uniq & L),
                  "distinct_endpoints_analysis_set": len(uniq & A),
                  "distinct_endpoints_nonlabelled": len(uniq - L),
                  "self_references": sum(1 for u, v in lst if u == v)}
    both = set(v for u in nonnull_ids for k in ("following", "follower") for v in allrec[u][k])
    ent["either_list"] = {"entries_total": ent["following"]["entries_total"] + ent["follower"]["entries_total"],
                          "distinct_endpoint_ids": len(both),
                          "distinct_endpoints_labelled": len(both & L),
                          "distinct_endpoints_analysis_set": len(both & A),
                          "distinct_endpoints_nonlabelled": len(both - L)}
    S["entries"] = ent

    # ---- 3. labelled -> labelled directed edges
    e_follow = set((u, v) for u in nonnull_ids for v in allrec[u]["following"] if v in L and v != u)
    e_follower = set((v, u) for u in nonnull_ids for v in allrec[u]["follower"] if v in L and v != u)
    union = e_follow | e_follower
    undirected = set(tuple(sorted(e)) for e in union)
    recip = sum(1 for (a, b) in union if (b, a) in union) // 2
    S["labelled_edges"] = {
        "from_following_lists_directed": len(e_follow),
        "from_follower_lists_directed": len(e_follower),
        "seen_in_both_lists": len(e_follow & e_follower),
        "union_directed_dedup": len(union),
        "undirected_pairs": len(undirected),
        "reciprocal_pairs": recip,
        "note": "self-loops excluded; 'seen_in_both_lists' = u lists v under following and v lists u under follower"}
    # restricted to the analysis set
    unionA = set(e for e in union if e[0] in A and e[1] in A)
    undA = set(tuple(sorted(e)) for e in unionA)
    S["labelled_edges"]["analysis_set_union_directed"] = len(unionA)
    S["labelled_edges"]["analysis_set_undirected_pairs"] = len(undA)
    S["labelled_edges"]["union_by_file_pair"] = dict(Counter(
        "-".join(sorted((src[a], src[b]))) for a, b in undirected))

    # label mixing (descriptive)
    mix = Counter()
    for a, b in undirected:
        mix["-".join(sorted(("bot" if lab[a] else "human", "bot" if lab[b] else "human")))] += 1
    S["labelled_edges"]["label_mixing_undirected"] = dict(mix)

    # ---- 4. degrees, isolated nodes, components
    ids = users.ID.tolist()
    pos = {i: k for k, i in enumerate(ids)}
    outd, ind, und = Counter(), Counter(), Counter()
    for a, b in union:
        outd[a] += 1
        ind[b] += 1
    for a, b in undirected:
        und[a] += 1
        und[b] += 1
    deg = pd.DataFrame({"ID": ids, "file": [src[i] for i in ids], "in_analysis_set": [i in A for i in ids],
                        "label": [lab[i] for i in ids], "neighbor_nonnull": [allrec[i] is not None for i in ids],
                        "out_degree": [outd[i] for i in ids], "in_degree": [ind[i] for i in ids],
                        "undirected_degree": [und[i] for i in ids]})
    deg.to_csv(OUT / "degree_labelled.csv", index=False)
    undA_deg = Counter()
    for a, b in undA:
        undA_deg[a] += 1
        undA_deg[b] += 1
    Aids = [i for i in ids if i in A]
    S["degree"] = {"labelled_11826_undirected": dsum(deg.undirected_degree),
                   "labelled_11826_out": dsum(deg.out_degree), "labelled_11826_in": dsum(deg.in_degree),
                   "analysis_set_11746_undirected_within_set": dsum([undA_deg[i] for i in Aids]),
                   "isolated_labelled_11826": int((deg.undirected_degree == 0).sum()),
                   "isolated_analysis_set_11746_within_set": int(sum(1 for i in Aids if undA_deg[i] == 0)),
                   "isolated_by_label_11826": {"bot": int(((deg.undirected_degree == 0) & (deg.label == 1)).sum()),
                                               "human": int(((deg.undirected_degree == 0) & (deg.label == 0)).sum())},
                   "isolated_among_neighbor_null_11826": int(((deg.undirected_degree == 0) & ~deg.neighbor_nonnull).sum())}
    r = [pos[a] for a, b in undirected] + [pos[b] for a, b in undirected]
    c = [pos[b] for a, b in undirected] + [pos[a] for a, b in undirected]
    M = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(ids), len(ids))).tocsr()
    ncomp, comp = connected_components(M, directed=False)
    sizes = np.bincount(comp)
    nontriv = sizes[sizes > 1]
    S["components_11826"] = {"n_components_incl_isolated": int(ncomp),
                             "n_components_size_ge2": int(len(nontriv)),
                             "largest_component": int(sizes.max()),
                             "second_largest": int(np.sort(sizes)[-2]) if len(sizes) > 1 else 0,
                             "nodes_in_components_size_ge2": int(nontriv.sum()),
                             "component_size_hist_ge2": {str(k): int(v) for k, v in
                                                         sorted(Counter(nontriv.tolist()).items())}}

    # ---- 5. split-wise edge counts (analysis set; undirected pairs within the analysis set)
    rows = []

    def split_row(protocol, parts):
        """parts: {'train': ids, 'test': ids, optionally 'dev': ids}"""
        where = {}
        for p, lst in parts.items():
            for i in lst:
                where[i] = p
        cnt = Counter()
        nbr_parts = {}
        for a, b in undA:
            pa, pb = where.get(a, "other"), where.get(b, "other")
            cnt["-".join(sorted((pa, pb)))] += 1
            nbr_parts.setdefault(a, set()).add(pb)
            nbr_parts.setdefault(b, set()).add(pa)
        test = parts["test"]
        row = {"protocol": protocol, "n_train": len(parts["train"]), "n_test": len(test),
               "n_dev": len(parts.get("dev", [])), "n_other": len(A) - sum(len(v) for v in parts.values())}
        keys = ["train-train", "test-train", "test-test", "other-train", "other-test", "other-other"]
        if "dev" in parts:
            keys += ["dev-train", "dev-test", "dev-dev", "dev-other"]
        for k in keys:
            row["edges_" + k] = cnt.get(k, 0)
        row["edges_total_within_analysis_set"] = len(undA)
        has_tr = sum(1 for i in test if "train" in nbr_parts.get(i, set()))
        has_any = sum(1 for i in test if i in nbr_parts)
        row["test_with_ge1_train_neighbour"] = has_tr
        row["test_share_ge1_train_neighbour"] = has_tr / len(test)
        row["test_with_ge1_labelled_neighbour_any_part"] = has_any
        row["test_share_ge1_labelled_neighbour_any_part"] = has_any / len(test)
        # mean number of train neighbours per test account
        ntr = Counter()
        for a, b in undA:
            pa, pb = where.get(a), where.get(b)
            if pa == "test" and pb == "train":
                ntr[a] += 1
            if pb == "test" and pa == "train":
                ntr[b] += 1
        row["mean_train_neighbours_per_test_account"] = float(np.mean([ntr[i] for i in test]))
        y = np.array([lab[i] for i in test])
        hv = np.array(["train" in nbr_parts.get(i, set()) for i in test])
        row["test_bots_share_ge1_train_neighbour"] = float(hv[y == 1].mean())
        row["test_humans_share_ge1_train_neighbour"] = float(hv[y == 0].mean())
        # field missing (null) - a possible label artefact for any graph model
        nn_te = np.array([allrec[i] is None for i in test])
        nn_tr = np.array([allrec[i] is None for i in parts["train"]])
        ytr = np.array([lab[i] for i in parts["train"]])
        row["test_neighbor_null_share_bots"] = float(nn_te[y == 1].mean())
        row["test_neighbor_null_share_humans"] = float(nn_te[y == 0].mean())
        row["train_neighbor_null_share_bots"] = float(nn_tr[ytr == 1].mean())
        row["train_neighbor_null_share_humans"] = float(nn_tr[ytr == 0].mean())
        if "dev" in parts:
            dev = parts["dev"]
            row["dev_share_ge1_train_neighbour"] = sum(1 for i in dev if "train" in nbr_parts.get(i, set())) / len(dev)
        rows.append(row)

    for prot in ["chrono", "rolling_1", "rolling_2", "rolling_3", "rolling_4"] + [f"random_{r}" for r in C.RUNS]:
        sp = load_split("all", prot)
        split_row(prot, {"train": sp["train"], "test": sp["test"]})
    so = load_split("official", "official")
    split_row("official_tweet_bearing", {"train": so["train"], "dev": so["dev"], "test": so["test"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "split_edges.csv", index=False)

    # official split on all 11,826 labelled accounts (tweetless included), from the full labelled graph
    where = dict(zip(users.ID, users.source))
    cnt = Counter("-".join(sorted((where[a], where[b]))) for a, b in undirected)
    nbrp = {}
    for a, b in undirected:
        nbrp.setdefault(a, set()).add(where[b])
        nbrp.setdefault(b, set()).add(where[a])
    test_all = users.loc[users.source == "test", "ID"].tolist()
    dev_all = users.loc[users.source == "dev", "ID"].tolist()
    S["official_all_11826"] = {"edge_counts_undirected": dict(cnt),
                               "test_share_ge1_train_neighbour": sum(1 for i in test_all if "train" in nbrp.get(i, set())) / len(test_all),
                               "dev_share_ge1_train_neighbour": sum(1 for i in dev_all if "train" in nbrp.get(i, set())) / len(dev_all),
                               "n_test": len(test_all), "n_dev": len(dev_all)}
    (OUT / "probe_summary.json").write_text(json.dumps(S, indent=2), encoding="utf-8")
    print(json.dumps({k: S[k] for k in ("coverage", "labelled_edges", "degree", "components_11826")}, indent=1)[:6000])
    print(df.round(4).T.to_string())


if __name__ == "__main__":
    main()
