#!/usr/bin/env bash
# E1 ambiguity probe: deterministic LR / Linear SVM chronological cells (F13, F13noVer) for every
# combination of text separator x NER 'total' definition x age unit. Run 0 only (deterministic).
cd "$(dirname "$0")/.."
for t in concat_space concat_newline concat_raw_space; do
 for n in total3 totalall; do
  for a in float int; do
   .env/python.exe code/run_grid.py --users train_subset --root repro/probes --tag "v_${t}_${n}_${a}" \
     --text $t --ner $n --age $a --protocols chrono --configs F13 F13noVer F1 --clfs LR SVM --runs 0 --jobs 6
  done
 done
done
