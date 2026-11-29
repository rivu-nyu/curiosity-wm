#!/usr/bin/env bash
# Findings 5-7: exploration fraction x imagination masking x seeds on Breakout.
#   fraction 0     -> vanilla DreamerV3 reproduction
#   fraction 0.5   -> mixed exploration (Finding 5), with/without masking (Finding 6)
#   all fractions  -> inverted-U sweep (Finding 7)
# Afterwards: python -m dreamerv3_explore.collect_scores runs/dreamer --out runs/dreamer/results.csv
set -euo pipefail
FRACTIONS="${FRACTIONS:-0 0.25 0.5 0.75}"
MASKS="${MASKS:-none actor}"
SEEDS="${SEEDS:-0 1 2}"
for seed in $SEEDS; do
  for f in $FRACTIONS; do
    for m in $MASKS; do
      if [ "$f" = "0" ] && [ "$m" != "none" ]; then continue; fi   # nothing to mask without exploration
      SEED=$seed EXPLORE_FRACTION=$f MASK=$m bash dreamerv3_explore/run_breakout.sh
    done
  done
done
