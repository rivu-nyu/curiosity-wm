#!/usr/bin/env bash
# All Breakout configurations in the README (Findings 6-9), for every seed.
#   fraction region mask
#   0        nohud  none   vanilla DreamerV3 reproduction
#   0.5      nohud  none   mixed exploration excluding HUD            (F6, F7, F9)
#   0.5      nohud  soft   + soft start-state weighting               (F6, F7)
#   0.5      nohud  hard   + hard start-state masking                 (F6, F7)
#   0.5      hud    none   mixed exploration including HUD            (F6, F9)
#   0.5      whole  none   whole-frame pixel change                   (F9)
#   0.25/0.75 nohud none|hard  exploration-fraction ablation          (F8)
# PROTOCOL=internal (default) or PROTOCOL=atari100k is passed through to run_breakout.sh;
# every run writes its exact settings to <logdir>/curiositywm_protocol.json.
# Afterwards: python -m dreamerv3_explore.collect_scores runs/dreamer
set -euo pipefail
SEEDS="${SEEDS:-0 1 2}"
CONFIGS=(
  "0 nohud none"
  "0.5 nohud none" "0.5 nohud soft" "0.5 nohud hard"
  "0.5 hud none" "0.5 whole none"
  "0.25 nohud none" "0.25 nohud hard"
  "0.75 nohud none" "0.75 nohud hard"
)
for seed in $SEEDS; do
  for cfg in "${CONFIGS[@]}"; do
    read -r f r m <<< "$cfg"
    SEED=$seed EXPLORE_FRACTION=$f REGIONS=$r MASK=$m bash dreamerv3_explore/run_breakout.sh
  done
done
