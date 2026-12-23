# Early Feature Fusion and Feature-Group Ablation for Bot Detection under Account-Creation-Cohort Shift on TwiBot-20

Feature-group ablations decide which inputs a bot detector should use, yet they are almost always measured
under random splits. This study measures how their conclusions carry over to later-created accounts, using
all 11,746 tweet-bearing labelled accounts of TwiBot-20.

## Main results

- **The choice of model carries over.** Text+Metadata, Text+Metadata+Activity, and the full representation
  lead under every pooled protocol and on the official validation set.
- **The standalone value of profile features does not.** Averaged over five classifiers, a random-split
  ablation overstates the Macro-F1 of Metadata on the newest fifth of accounts by 0.2921 (95% interval
  0.2724–0.3113), against 0.0304 for Text.
- **The full XGBoost model** falls from 0.8604 (random split) to 0.7454 (chronological split) Macro-F1, almost
  entirely through human recall (0.7688 to 0.5147).
- **Official split:** the model selected on the validation set reaches a test accuracy of 0.8673.

## Repository layout

| Path | Content |
|---|---|
| `code/` | Full pipeline: feature extraction, splits, classifiers, baselines, graph reference, analyses |
| `code/config.py` | Paths, fixed hyperparameters, and the definition of every feature configuration |
| `code/baselines/` | Re-implemented profile-based detector of Yang et al. (AAAI 2020) and its rate-only variants |
| `code/gnn/` | BotRGCN-style relational network on the labelled follow subgraph, with controls |
| `code/analysis/` | Bootstrap intervals, transfer and overlap audits, selection regret, figures |
| `code/tests/` | Leakage and guard tests |
| `outputs/` | Predictions of every repetition under every protocol, metrics, and analysis results |
| `outputs/prereg/` | Analysis-specification files and their SHA-256 digests |
| `tools/prediction_files.py` | Restores account identifiers and labels in the prediction files |

## Data

**The dataset is not included.** TwiBot-20 is distributed by its authors
([Feng et al., CIKM 2021](https://doi.org/10.1145/3459637.3482019)); please request it through
[their repository](https://github.com/BunsenFeng/TwiBot-20) and place the labelled files here:

```
data/train.json
data/dev.json
data/test.json
```

`support.json` is not needed and is never read.

For the same reason, the shared prediction files contain **no account identifiers and no gold labels**. Accounts
are given by their position in the labelled data (train, then dev, then test, in file order). With the three
files in place, the following command restores the original files, which the analysis scripts read:

```
python tools/prediction_files.py restore
```

Also left out, because they hold account records or are large: the feature and embedding cache
(`outputs/cache/`), the follow edges and per-account degrees, the per-account identifier lists of the
text-overlap audits, and the fitted models of the official split (about 6 GB). The code regenerates all of them.

## Setup

Python 3.11. A CUDA GPU is recommended for the RoBERTa embeddings; the classifiers run on the CPU.

```
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The results were produced on Windows 10 with an NVIDIA RTX 5060 Ti (16 GB). The two shell scripts call
`.env/python.exe`; change this path to your own interpreter.

## Reproducing the experiments

Run all commands from the repository root. The runners skip prediction files that already exist, so to refit from
scratch move the shared `outputs/` folder aside first, but keep `outputs/prereg/`, `outputs/gnn/design_*`, and
`outputs/gnn_longcap/design_*`, which the scripts check. Create a `logs/` folder for the shell scripts.

1. **Features and splits**
   ```
   python code/build_users.py
   python code/profile_features.py
   python code/embed_text.py --mode concat --variant raw_space
   python code/embed_text.py --mode pertweet
   python code/extract_ner.py
   python code/splits.py
   python code/manifest.py
   ```
2. **Random, chronological, and rolling-origin protocols**, with mean-pooled text, account-age ablation, and
   selection-regret fits: `bash code/stage5_pooled.sh`
3. **Official split**
   ```
   python code/official.py fit_dev
   python code/official.py freeze
   python code/official.py evaluate_test
   ```
4. **Profile baseline:** `code/baselines/yang2020.py`, then `code/baselines/yang2020_rates.py`
5. **Graph reference:** `code/gnn/train.py` (`pooled`, `official_fit`, `official_freeze`), then
   `code/gnn/analyze.py` (`pooled`, `official`); the runs with the higher epoch cap use `train_longcap.py` and
   `analyze_longcap.py`
6. **Analyses:** the scripts in `code/analysis/`, starting with `pooled_summary.py` and `bootstrap_pooled.py`

Each script documents its inputs, outputs, and options in its header.

## Where to find the results of the paper

| Paper | Files under `outputs/` |
|---|---|
| Table 4 (dataset and splits) | `audits/table4_stats.json` |
| Table 5 (best results) | `main_grid/best_per_protocol_concat.csv`, `official/table12_rows.csv` |
| Table 6 (configurations by protocol) | `main_grid/best_per_config_concat.csv`, `main_grid/rolling_best_per_config_concat.csv` |
| Table 7 (rolling folds) | `main_grid/rolling_F13_concat.csv` |
| Table 8 (official split) | `official/table12_rows.csv` |
| Table 9 (account-age ablation) | `age_ablation/cell_means_age.csv`, `bootstrap/paired_deltas.csv` |
| Tables 10–11 (graph reference) | `gnn/summary_pooled.csv`, `gnn/drops.csv`, `gnn/paired_pooled.csv`, `gnn/official/` |
| Table 12 (overstatement) | `transfer_audit/r2_paired_overstatement.csv` |
| Figure 2 | `figs/fig2_tsne.png` |
| Figures 3–4 | `figs/fig3_confusion_random_F13XGB_final.png`, `figs/fig4_confusion_temporal_F13XGB_final.png` |

Per-repetition predictions are in the `preds/` folders (`dev_preds/` and `test_preds/` for the official split),
named `<protocol>__<configuration>__<classifier>__run<k>.npz`. Some file names and code comments use the table
numbers and experiment codes (E1–E13) of the analysis plan, which differ from the numbering in the paper.

### Feature configurations

| Code | Features | Code | Features |
|---|---|---|---|
| F1 | Text | F9 | Text + Metadata |
| F2 | NER | F10 | Text + Activity |
| F3 | Metadata | F11 | Text + Metadata + Activity |
| F4 | Activity | F12 | NER + Metadata + Activity |
| F5 | Verification status | F13 | Full (Text + NER + Metadata + Activity) |
| F6 | Metadata without verification | F14 | Account age |
| F7 | Metadata + Activity | F15 | Metadata without account age |
| F8 | Text + NER | F16 | Full without account age |

## Citation

If you use this code, please cite the paper:

> Esraa Ahmed Ferwana, Emrullah Sonuç, "Early feature fusion and feature-group ablation for bot detection under
> account-creation-cohort shift on TwiBot-20", *Engineering Science and Technology, an International Journal*,
> vol. 86, 102638, 2027. [doi:10.1016/j.jestch.2026.102638](https://doi.org/10.1016/j.jestch.2026.102638)

```bibtex
@article{ferwana2027early,
  author  = {Ferwana, Esraa Ahmed and Sonu{\c{c}}, Emrullah},
  title   = {Early feature fusion and feature-group ablation for bot detection under
             account-creation-cohort shift on {TwiBot-20}},
  journal = {Engineering Science and Technology, an International Journal},
  volume  = {86},
  pages   = {102638},
  year    = {2027},
  issn    = {2215-0986},
  doi     = {10.1016/j.jestch.2026.102638},
  url     = {https://www.sciencedirect.com/science/article/pii/S2215098626003642}
}
```

Please also cite the TwiBot-20 dataset ([doi:10.1145/3459637.3482019](https://doi.org/10.1145/3459637.3482019)):

```bibtex
@inproceedings{feng2021twibot20,
  author    = {Feng, Shangbin and Wan, Herun and Wang, Ningnan and Li, Jundong and Luo, Minnan},
  title     = {{TwiBot-20}: A Comprehensive {Twitter} Bot Detection Benchmark},
  booktitle = {Proceedings of the 30th ACM International Conference on Information \& Knowledge Management},
  series    = {CIKM '21},
  pages     = {4485--4494},
  year      = {2021},
  publisher = {ACM},
  doi       = {10.1145/3459637.3482019}
}
```

## License

Released under the [MIT License](LICENSE). The license does not cover the TwiBot-20 dataset, which is subject to
the terms of its authors.
