#!/bin/bash
# run_all.sh: the whole RAPIDS phase 1 pipeline, start to finish.
# Run from the repo root:  bash run_all.sh
# On a Mac, keep it awake: caffeinate -i bash run_all.sh
#
# Any run whose checkpoint already exists is NOT retrained, so on this
# laptop it only re-evaluates. On a fresh clone it trains all 6 models.

set -e            # stop at the first command that fails
set -o pipefail   # ...even if that command is piped into tee

echo "=== 1. Normalisation stats (train split only) ==="
python -u 02_compute_stats.py
python -u 02c_compute_s2_stats.py

echo "=== 2. Training: 2 models x 5 seeds ==="
for mode in radar fusion; do
    for seed in 42 1 2 3 4; do
        if [ -f "checkpoints/${mode}_seed${seed}_best.pt" ]; then
            echo "skip ${mode} seed ${seed} (checkpoint exists)"
        else
            python -u train.py $mode $seed | tee logs/${mode}_seed${seed}.txt
        fi
    done
done

echo "=== 3. Evaluation ==="
python -u evaluate.py radar  | tee results/results_radar.txt
python -u evaluate.py fusion | tee results/results_fusion.txt
python -u otsu_baseline.py   | tee results/results_otsu.txt

echo "=== 4. Error analysis ==="
python -u error_analysis.py  | tee results/error_analysis_valid.txt

echo "=== 5. Figures ==="
python -u make_figures.py
python -u make_example_figure.py

echo "=== Done. Results in results/, figures in figures/ ==="
