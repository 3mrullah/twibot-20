#!/usr/bin/env bash
# Stage 5 pooled grids (users = all 11,746 tweet-bearing accounts). Resumable: run_grid skips
# finished cells. Logs in logs/s5_*.log.
set -e
cd "$(dirname "$0")/.."
PY=.env/python.exe
J=8
# E2: random + chronological, 13 configurations + verification diagnostic (Table 10), concat text
$PY code/run_grid.py --users all --root main_grid --tag concat --protocols random chrono \
    --configs F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 F11 F12 F13 F13noVer --jobs $J > logs/s5_e2_main.log 2>&1
# E7: mean-pooled text, F1 F8-F11 F13, random + chrono; rolling F13
$PY code/run_grid.py --users all --root meanpool_grid --tag meanpool --text meanpool \
    --protocols random chrono --configs F1 F8 F9 F10 F11 F13 --jobs $J > logs/s5_e7_meanpool.log 2>&1
$PY code/run_grid.py --users all --root meanpool_grid --tag meanpool --text meanpool \
    --protocols rolling_1 rolling_2 rolling_3 rolling_4 --configs F13 --jobs $J > logs/s5_e7_meanpool_rolling.log 2>&1
# E8: age ablation F14-F16, random + chrono; rolling F16
$PY code/run_grid.py --users all --root age_ablation --tag concat --protocols random chrono \
    --configs F14 F15 F16 --jobs $J > logs/s5_e8_age.log 2>&1
$PY code/run_grid.py --users all --root age_ablation --tag concat \
    --protocols rolling_1 rolling_2 rolling_3 rolling_4 --configs F16 --jobs $J > logs/s5_e8_age_rolling.log 2>&1
# E2b: rolling-origin, all 13 configurations (+ verification diagnostic)
$PY code/run_grid.py --users all --root main_grid --tag concat \
    --protocols rolling_1 rolling_2 rolling_3 rolling_4 --configs all13 --jobs $J > logs/s5_e2b_rolling.log 2>&1
# E10: validation fits (65 concat cells x 5 runs) for chrono (== rolling_3) and rolling folds 2, 4
$PY code/e10_splits.py > logs/s5_e10_splits.log 2>&1
$PY code/run_grid.py --users all --root selection_regret --tag concat \
    --protocols e10_chrono_a e10_chrono_b e10_rolling_2_a e10_rolling_2_b e10_rolling_4_a e10_rolling_4_b \
    --configs all13 --jobs $J > logs/s5_e10_fits.log 2>&1
echo "pooled grids finished" > logs/s5_pooled_done.flag
