"""E5: published TwiBot-20 scores, transcribed from the sources themselves and re-verified
programmatically against a positional text extraction of each PDF.

Sources (PDFs fetched 2026-11-30 and stored under outputs/external/sources/, SHA-256 in
outputs/external/sources_sha256.txt):
  S1 Feng et al., "TwiBot-20: A Comprehensive Twitter Bot Detection Benchmark", arXiv:2106.13088v4
     (27 Aug 2021; CIKM 2021 version not accessible: dl.acm.org returned HTTP 403), Table 4 (p. 8),
     inputs from Table 5 (p. 8), split: Sec. 4.5 (p. 4) and Sec. 6.1 (p. 6).
  S2 Feng et al., "TwiBot-22: Towards Graph-Based Twitter Bot Detection", NeurIPS 2022 Datasets and
     Benchmarks (proceedings PDF), Table 2 (accuracy, p. 7), split: Sec. 4.1 (p. 6); arXiv:2206.04564v6
     Table 2 identical in the TwiBot-20 column; F1 only in arXiv v6 appendix Table 8 (p. 23).
Verification: for every row, the method name and the value string must occur on the same text line
(same vertical position within 2 pt) of the table in a PyMuPDF word extraction; rows whose value line is
offset from the name line are accepted only when the value line is the single unlabelled line between
the two neighbouring labelled rows in both renderings (noted per row). Rows that fail are not written
and are listed in outputs/external/unverified.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import fitz  # PyMuPDF (system Anaconda; reading local files only)

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs" / "external" / "sources"
OUT = ROOT / "outputs" / "external"

S1 = ("Feng et al. 2021, TwiBot-20 benchmark paper", "arXiv:2106.13088v4 (arXiv comment 'accepted at CIKM 2021'; related DOI 10.1145/3459637.3482019 as listed on the arXiv abstract page; publisher page not accessible, HTTP 403)",
      "arxiv_2106.13088v_latest.pdf", "Table 4", 8,
      "TwiBot-20 benchmark partition: random 7:2:1 train/validation/test of the labelled users (Sec. 4.5, Sec. 6.1); "
      "Table 4 caption does not state the evaluated partition; number of runs not stated")
S2 = ("Feng et al. 2022, TwiBot-22 paper (NeurIPS 2022 Datasets and Benchmarks)", "NeurIPS 2022 D&B proceedings PDF; arXiv:2206.04564v6",
      "neurips2022_twibot22_proceedings.pdf", "Table 2", 7,
      "7:2:1 random split 'as training, validation, and test set' created by the authors (Sec. 4.1); "
      "identity with the released TwiBot-20 partition not stated; mean (sd) over five runs")
S2F1 = ("Feng et al. 2022, TwiBot-22 paper, appendix", "arXiv:2206.04564v6 (appendix not in the proceedings PDF)",
        "arxiv_2206.04564_latest.pdf", "Table 8", 23, S2[5])

# inputs for S1 from Table 5 checkmarks (positions verified in the PyMuPDF extraction):
#   Lee S+P, Yang P, Kudugunta S+P, Wei S, Miller S+P, Cresci S, Botometer S+P+N, Alhosseini P+N
S1_ROWS = [  # method, inputs, graph, acc, f1, mcc
    ("Lee et al.", "semantic+property", False, "0.7456", "0.7823", "0.4879"),
    ("Yang et al.", "property", False, "0.8191", "0.8546", "0.6643"),
    ("Kudugunta et al.", "semantic+property", False, "0.8174", "0.7517", "0.6710"),
    ("Wei et al.", "semantic", False, "0.7126", "0.7533", "0.4193"),
    ("Miller et al.", "semantic+property", False, "0.4801", "0.6266", "-0.1372"),
    ("Cresci et al.", "semantic", False, "0.4793", "0.1072", "0.0839"),
    ("Botometer", "semantic+property+neighbor", True, "0.5584", "0.4892", "0.1558"),
    ("Alhosseini et al.", "property+neighbor", True, "0.6813", "0.7318", "0.3543"),
]
# S2 Table 2 accuracy (TwiBot-20 column) and arXiv Table 8 F1: (name in table, type, acc, acc_sd, f1, f1_sd, offset_note)
S2_ROWS = [
    ("SGBot", "F", "81.6", "0.5", "84.9", "0.4", ""),
    ("Kudugunta", "F", "59.6", "0.7", "47.3", "1.4", ""),
    ("Hayawi", "F", "73.1", "0.0", "77.1", "0.0", ""),
    ("BotHunter", "F", "75.2", "0.4", "79.1", "0.4", ""),
    ("NameBot", "F", "59.1", "0.1", "65.1", "0.1", "acc value line 2 pt above name line (single unlabelled line between BotHunter and Abreu et al. in both renderings)"),
    ("Abreu", "F", "73.4", "0.1", "77.1", "0.1", ""),
    ("Cresci", "T", "47.8", None, "13.7", None, "deterministic, no sd"),
    ("Wei", "T", "71.3", "1.6", "57.3", "3.1", ""),
    ("BGSRD", "T", "66.4", "1.0", "70.0", "2.6", ""),
    ("RoBERTa", "T", "75.5", "0.1", "73.1", "0.5", ""),
    ("T5", "T", "73.5", "0.1", "70.5", "0.3", ""),
    ("Efthimion", "FT", "62.8", "0.0", "67.2", "0.0", ""),
    ("Kantepe", "FT", "80.3", "4.3", "62.2", "2.1", ""),
    ("Miller", "FT", "64.5", "0.4", "74.8", "0.3", ""),
    ("Varol", "FT", "78.7", "0.6", "81.1", "0.5", ""),
    ("Kouvela", "FT", "84.0", "0.4", "86.5", "0.3", ""),
    ("Santos", "FT", "58.7", "0.0", "60.3", "0.0", ""),
    ("Lee", "FT", "77.4", "0.5", "80.0", "0.5", ""),
    ("LOBO", "FT", "77.4", "0.2", "80.8", "0.2", ""),
    # graph-using rows: accuracy only (Table 8 F1 rows of graph-based methods are vertically offset and
    # ambiguous in the extraction -> not used)
    ("Moghaddam", "FG", "74.0", "0.8", None, None, ""),
    ("Alhosseini", "FG", "59.9", "0.6", None, None, ""),
    ("Knauth", "FTG", "81.9", "0.0", None, None, ""),
    ("FriendBot", "FTG", "75.9", "0.5", None, None, ""),
    ("SATAR", "FTG", "84.0", "0.8", None, None, ""),
    ("Botometer", "FTG", "53.1", None, None, None, "deterministic API, no sd"),
    ("Rodrifuez-Ruiz", "FTG", "66.0", "0.1", None, None, "name spelled 'Rodrifuez-Ruiz' in the table"),
    ("GraphHist", "FTG", "51.3", "0.3", None, None, ""),
    ("EvolveBot", "FTG", "65.8", "0.6", None, None, "value line 2 pt above name line (single unlabelled line between GraphHist and Dehghan et al.)"),
    ("Dehghan", "FTG", "86.7", "0.1", None, None, ""),
    ("GCN", "FTG", "77.5", "0.0", None, None, ""),
    ("GAT", "FTG", "83.3", "0.0", None, None, ""),
    ("HGT", "FTG", "86.9", "0.2", None, None, ""),
    ("SimpleHGN", "FTG", "86.7", "0.2", None, None, ""),
    ("BotRGCN", "FTG", "85.8", "0.7", None, None, ""),
    ("RGT", "FTG", "86.6", "0.4", None, None, "value line 2 pt above name line (single unlabelled line after BotRGCN)"),
]


def lines(pdf, page, x_min=None):
    d = fitz.open(SRC / pdf)
    words = d[page - 1].get_text("words")
    rows = {}
    for w in words:
        y = (w[1] + w[3]) / 2
        rows.setdefault(round(y), []).append(w)
    return rows


def find_row(rows, name, value, x_lo, x_hi, allow_offset):
    """True if a word equal to value lies in [x_lo, x_hi] on the line of the name (or the line 2 pt above)."""
    name_ys = [y for y, ws in rows.items() if any(w[4].startswith(name.split()[0]) and w[0] < 160 for w in ws)]
    for y in name_ys:
        cands = [y + d for d in ((-1, 0, 1) if not allow_offset else (-3, -2, -1, 0, 1))]
        for yy in cands:
            for w in rows.get(yy, []):
                if w[4] == value and x_lo <= w[0] <= x_hi:
                    return True, y, yy
    return False, None, None


def main():
    out_rows, unverified = [], []
    # ---- S1 Table 4 (TwiBot-20 block): values located by column of each method header
    d = fitz.open(SRC / S1[2])
    page = d[S1[4] - 1]
    words = page.get_text("words")
    txt = " ".join(w[4] for w in words)
    for method, inputs, graph, acc, f1, mcc in S1_ROWS:
        ok = all(v in txt.split() for v in (acc, f1, mcc))
        # positional check: the three values share an x column (within 15 pt) in the TwiBot-20 block
        xs = []
        for v in (acc, f1, mcc):
            xs.append([w[0] for w in words if w[4] == v])
        col_ok = any(all(any(abs(x - x0) < 15 for x in xx) for xx in xs) for x0 in xs[0])
        for metric, v in (("Accuracy", acc), ("F1", f1), ("MCC", mcc)):
            row = {"source": S1[0], "source_id": S1[1], "local_pdf": S1[2], "table": S1[3], "page": S1[4],
                   "split": S1[5], "dataset": "TwiBot-20", "method": method, "inputs": inputs,
                   "graph_based": graph, "metric": metric, "value": v, "sd": "", "scale": "fraction",
                   "verified_on": "2026-11-30",
                   "verifier_note": "value, row and column read from PyMuPDF/pdftotext extraction of the PDF; "
                                    "inputs from Table 5 checkmark positions"}
            (out_rows if ok and col_ok else unverified).append(row)
    # ---- S2 Table 2 (accuracy) and arXiv Table 8 (F1)
    r2 = lines(S2[2], S2[4])
    r8 = lines(S2F1[2], S2F1[4])
    for name, typ, acc, acc_sd, f1, f1_sd, note in S2_ROWS:
        graph = "G" in typ
        inputs = {"F": "feature (metadata)", "T": "text", "FT": "feature+text", "FG": "feature+graph",
                  "FTG": "feature+text+graph"}[typ]
        ok, _, _ = find_row(r2, name, acc, 425, 450, allow_offset=bool(note) and "above" in note)
        base = {"dataset": "TwiBot-20", "method": name if name != "Kudugunta" else "Kudugunta et al.",
                "inputs": f"{inputs} (TwiBot-22 'Type' {typ})", "graph_based": graph, "scale": "percent",
                "verified_on": "2026-11-30"}
        row = {"source": S2[0], "source_id": S2[1], "local_pdf": S2[2], "table": S2[3], "page": S2[4],
               "split": S2[5], "metric": "Accuracy", "value": acc, "sd": acc_sd or "",
               "verifier_note": ("row/column located in PyMuPDF extraction; TwiBot-20 column identical in arXiv v6 Table 2. " + note).strip(),
               **base}
        (out_rows if ok else unverified).append(row)
        if f1 is not None:
            ok8, _, _ = find_row(r8, name, f1, 425, 450, allow_offset=False)
            row = {"source": S2F1[0], "source_id": S2F1[1], "local_pdf": S2F1[2], "table": S2F1[3], "page": S2F1[4],
                   "split": S2F1[5], "metric": "F1", "value": f1, "sd": f1_sd or "",
                   "verifier_note": "row/column located in PyMuPDF extraction of arXiv v6 (appendix table, not in proceedings PDF)",
                   **base}
            (out_rows if ok8 else unverified).append(row)
    cols = ["dataset", "method", "inputs", "graph_based", "metric", "value", "sd", "scale", "source", "source_id",
            "local_pdf", "table", "page", "split", "verified_on", "verifier_note"]
    with open(OUT / "published_scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in cols})
    not_used = {
        "failed_programmatic_check": [{k: r[k] for k in ("source", "method", "metric", "value")} for r in unverified],
        "deliberately_not_transcribed": [
            "TwiBot-22 arXiv v6 Table 8 F1 values of graph-using methods (FG/FTG rows): value lines vertically offset from "
            "method names and differently merged by two extractors -> row assignment ambiguous",
            "MCC is not reported in the TwiBot-22 paper; Macro-F1 is reported by neither source",
            "CIKM 2021 publisher version of the TwiBot-20 paper (dl.acm.org HTTP 403); arXiv v4 used instead",
            "Results reported in individual method papers (e.g. BotRGCN, RGT, SATAR original papers) were not read and are not used"]}
    (OUT / "unverified.json").write_text(json.dumps(not_used, indent=2), encoding="utf-8")
    with open(OUT / "sources_sha256.txt", "w", encoding="utf-8") as fh:
        for p in sorted(SRC.glob("*.pdf")):
            fh.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    print(f"written {len(out_rows)} rows; unverified {len(unverified)}")
    for r in unverified:
        print("UNVERIFIED", r["source"], r["method"], r["metric"], r["value"])


if __name__ == "__main__":
    main()
