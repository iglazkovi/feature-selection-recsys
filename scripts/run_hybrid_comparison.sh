#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

dataset="${1:-amazon_beauty}"
experiment="${2:-itemknn_hybridsvd_full_${dataset}_v1}"
trials="${3:-9}"
mkdir -p results

python -u scripts/coldstart.py \
  --exp_name "$experiment" \
  --dataset "$dataset" \
  --models itemknn hybridsvd \
  --selection no all random frequent popular mrbess cover \
    canonical canonical_maxvol_als canonical_maxvol_freq \
  --split temporal \
  --time_split all_remaining \
  --percentiles 0.01 0.05 0.1 0.2 0.3 \
  --steps 0 1 2 3 5 \
  --validation_steps 0 1 2 3 5 \
  --itemknn_history_weights 0.1 0.25 0.5 0.75 0.9 \
  --use_item_history \
  --n_trials "$trials" \
  2>&1 | tee "results/${experiment}.log"
