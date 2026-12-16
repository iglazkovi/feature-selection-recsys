#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

fast_models=false
if [[ "${1:-}" == --fast-models ]]; then
  fast_models=true
  shift
fi

dataset="${1:-beeradvocate}"
experiment="${2:-itemknn_hybridsvd_fixed_holdout_${dataset}_v1}"
trials="${3:-9}"

holdout_size=3
steps=(0 1 2 3 5)
case "$dataset" in
  amazon_beauty)
    holdout_size=1
    steps=(0 1)
    ;;
  amazon_beauty_2014|amazon_video_games|amazon_video_games_2018)
    steps=(0 1 2 3)
    ;;
  beeradvocate|ebnerd|goodreads_crime|hm|mind|steam)
    holdout_size=5
    ;;
esac

holdout_size="${4:-$holdout_size}"
if (( $# > 4 )); then
  steps=("${@:5}")
fi

if [[ ! "$trials" =~ ^[1-9][0-9]*$ || ! "$holdout_size" =~ ^[1-9][0-9]*$ ]]; then
  echo 'n_trials and holdout_size must be positive integers.' >&2
  exit 2
fi

history_options=(--use_item_history)
if [[ "$fast_models" == true ]]; then
  history_options+=(--fast_models)
fi
has_positive_step=false
for step in "${steps[@]}"; do
  if [[ ! "$step" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo 'Steps must be nonnegative integers.' >&2
    exit 2
  fi
  if [[ "$step" != 0 ]]; then
    has_positive_step=true
  fi
done
if [[ "$has_positive_step" == true ]]; then
  history_options+=(--itemknn_history_weights 0.1 0.25 0.5 0.75 0.9)
fi

config_dir="$(mktemp -d)"
trap 'rm -rf -- "$config_dir"' EXIT
cp -R scripts/configs/. "$config_dir/"
printf 'holdout_size: %s\n' "$holdout_size" > "$config_dir/time_splits/fixed_holdout.yml"

mkdir -p results
python -u scripts/coldstart.py \
  --config_path "$config_dir" \
  --exp_name "$experiment" \
  --dataset "$dataset" \
  --models itemknn hybridsvd \
  --selection no all random frequent popular mrbess cover \
    canonical canonical_maxvol_als canonical_maxvol_freq \
  --split temporal \
  --time_split fixed_holdout \
  --percentiles 0.01 0.05 0.1 0.2 0.3 \
  --steps "${steps[@]}" \
  --validation_steps "${steps[@]}" \
  "${history_options[@]}" \
  --n_trials "$trials" \
  2>&1 | tee "results/${experiment}.log"
