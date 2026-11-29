#!/usr/bin/env bash
# Train DreamerV3 on Atari Breakout with the CuriosityWM mixed exploration batch.
# Prerequisite: the official DreamerV3 repo is cloned and patched (see dreamerv3_explore/README.md).
#
#   DREAMER_DIR       path to the dreamerv3 clone                    (default: external/dreamerv3)
#   STEPS             agent-step budget summed over all envs         (default: 1e5)
#   EXPLORE_FRACTION  fraction of the 32 envs that explore           (default: 0.5)
#   MASK              none | actor | actor_critic (imagination mask) (default: none)
#   SEED              random seed                                    (default: 0)
#   LOGDIR            output directory
set -euo pipefail
DREAMER_DIR="${DREAMER_DIR:-external/dreamerv3}"
STEPS="${STEPS:-1e5}"
SEED="${SEED:-0}"
export CURIOSITYWM_EXPLORE_FRACTION="${EXPLORE_FRACTION:-0.5}"
export CURIOSITYWM_MASK="${MASK:-none}"
LOGDIR="${LOGDIR:-runs/dreamer/breakout_f${CURIOSITYWM_EXPLORE_FRACTION}_${CURIOSITYWM_MASK}_s${SEED}}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

echo "explore_fraction=$CURIOSITYWM_EXPLORE_FRACTION mask=$CURIOSITYWM_MASK seed=$SEED -> $LOGDIR"
python "$DREAMER_DIR/dreamerv3/main.py" \
  --logdir "$LOGDIR" \
  --configs atari \
  --task atari_breakout \
  --env.atari.actions all \
  --run.envs 32 \
  --run.steps "$STEPS" \
  --seed "$SEED"
