#!/usr/bin/env bash
# Train DreamerV3 on Atari Breakout with the CuriosityWM mixed exploration batch.
# Prerequisite: the official DreamerV3 repo is cloned and patched (see dreamerv3_explore/README.md).
#
#   DREAMER_DIR       path to the dreamerv3 clone                          (default: external/dreamerv3)
#   STEPS             agent-step budget summed over all 32 envs            (default: 1e5)
#   EXPLORE_FRACTION  fraction of envs that explore (0 = vanilla)          (default: 0.5)
#   REGIONS           nohud | hud | whole  (pixel-change explorer regions) (default: nohud)
#   MASK              none | soft | hard   (imagination start states)      (default: none)
#   SOFT_ALPHA        relative weight of exploratory starts for MASK=soft  (default: 0.25)
#   SEED              random seed                                          (default: 0)
#   LOGDIR            output directory
set -euo pipefail
DREAMER_DIR="${DREAMER_DIR:-external/dreamerv3}"
STEPS="${STEPS:-1e5}"
SEED="${SEED:-0}"
export CURIOSITYWM_EXPLORE_FRACTION="${EXPLORE_FRACTION:-0.5}"
export CURIOSITYWM_REGIONS="${REGIONS:-nohud}"
export CURIOSITYWM_MASK="${MASK:-none}"
export CURIOSITYWM_SOFT_ALPHA="${SOFT_ALPHA:-0.25}"
TAG="f${CURIOSITYWM_EXPLORE_FRACTION}_${CURIOSITYWM_MASK}_${CURIOSITYWM_REGIONS}"
LOGDIR="${LOGDIR:-runs/dreamer/breakout_${TAG}_s${SEED}}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

echo "explore_fraction=$CURIOSITYWM_EXPLORE_FRACTION regions=$CURIOSITYWM_REGIONS mask=$CURIOSITYWM_MASK seed=$SEED -> $LOGDIR"
python "$DREAMER_DIR/dreamerv3/main.py" \
  --logdir "$LOGDIR" \
  --configs atari \
  --task atari_breakout \
  --env.atari.actions all \
  --run.envs 32 \
  --run.steps "$STEPS" \
  --seed "$SEED"
