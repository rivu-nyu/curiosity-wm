#!/usr/bin/env bash
# Train DreamerV3 with the mixed exploration batch on Atari Breakout.
# Prerequisite: the official DreamerV3 repo is cloned and patched (see dreamerv3_explore/README.md).
#   DREAMER_DIR  path to the dreamerv3 clone   (default: ./external/dreamerv3)
#   STEPS        environment steps             (default: 1e5, as in our report)
set -euo pipefail
DREAMER_DIR="${DREAMER_DIR:-external/dreamerv3}"
STEPS="${STEPS:-1e5}"
LOGDIR="${LOGDIR:-$HOME/logdir/dreamer_explore/$(date +%Y%m%d-%H%M%S)}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

python "$DREAMER_DIR/dreamerv3/main.py" \
  --logdir "$LOGDIR" \
  --configs atari \
  --task atari_breakout \
  --env.atari.actions all \
  --run.envs 32 \
  --run.steps "$STEPS"
