#!/usr/bin/env bash
# Train DreamerV3 on Atari Breakout with the CuriosityWM mixed exploration batch.
# Prerequisite: the official DreamerV3 repo is cloned and patched (see dreamerv3_explore/README.md).
#
# Every setting that affects the score is passed explicitly, so results never depend on
# DreamerV3's defaults (values below were checked against dreamerv3/configs.yaml).
#
# PROTOCOL selects the base preset:
#   internal   DreamerV3 `atari` preset - the configuration of our internal reproduction:
#              96x96 grayscale, repeat 4, sticky actions ON, full 18-action set, train ratio 32
#   atari100k  DreamerV3 `atari100k` preset - the published Atari 100k protocol behind
#              DreamerV3's ~31 on Breakout: 64x64 colour, repeat 4, sticky actions OFF,
#              minimal action set, train ratio 256, 1 env, 110k agent steps.
#              Mixed exploration still needs 32 envs, which is the one remaining difference.
#
# Variables (override any of them on the command line):
#   DREAMER_DIR       path to the dreamerv3 clone                          (default: external/dreamerv3)
#   PROTOCOL          internal | atari100k                                 (default: internal)
#   STEPS             agent steps summed over all envs (DreamerV3 run.steps counts every
#                     environment transition; one step = one action = 4 frames)  (default: 1e5)
#   ENVS              parallel environments                                (default: 32)
#   TRAIN_RATIO       replayed steps trained per environment step          (preset default)
#   STICKY            sticky actions (repeat_action_probability 0.25)      (preset default)
#   ACTIONS           all (18) | needed (minimal set)                      (preset default)
#   REPEAT            action repeat in frames                              (default: 4)
#   EXPLORE_FRACTION  fraction of envs that explore (0 = vanilla)          (default: 0.5)
#   REGIONS           nohud | hud | whole  (pixel-change explorer regions) (default: nohud)
#   MASK              none | soft | hard   (imagination start states)      (default: none)
#   SOFT_ALPHA        relative weight of exploratory starts for MASK=soft  (default: 0.25)
#   SEED              random seed                                          (default: 0)
#   LOGDIR            output directory
set -euo pipefail
DREAMER_DIR="${DREAMER_DIR:-external/dreamerv3}"
PROTOCOL="${PROTOCOL:-internal}"
case "$PROTOCOL" in
  internal)  PRESET=atari;     SUITE=atari;     DEF_TRAIN_RATIO=32;  DEF_STICKY=True;  DEF_ACTIONS=all;    DEF_GRAY=True ;;
  atari100k) PRESET=atari100k; SUITE=atari100k; DEF_TRAIN_RATIO=256; DEF_STICKY=False; DEF_ACTIONS=needed; DEF_GRAY=False ;;
  *) echo "PROTOCOL must be internal or atari100k" >&2; exit 1 ;;
esac
STEPS="${STEPS:-1e5}"
ENVS="${ENVS:-32}"
TRAIN_RATIO="${TRAIN_RATIO:-$DEF_TRAIN_RATIO}"
STICKY="${STICKY:-$DEF_STICKY}"
ACTIONS="${ACTIONS:-$DEF_ACTIONS}"
GRAY="${GRAY:-$DEF_GRAY}"
REPEAT="${REPEAT:-4}"
SEED="${SEED:-0}"
export CURIOSITYWM_EXPLORE_FRACTION="${EXPLORE_FRACTION:-0.5}"
export CURIOSITYWM_REGIONS="${REGIONS:-nohud}"
export CURIOSITYWM_MASK="${MASK:-none}"
export CURIOSITYWM_SOFT_ALPHA="${SOFT_ALPHA:-0.25}"
if [ "$ACTIONS" = "all" ]; then export CURIOSITYWM_NUM_ACTIONS=18; else export CURIOSITYWM_NUM_ACTIONS=4; fi
PTAG=""; [ "$PROTOCOL" != "internal" ] && PTAG="${PROTOCOL}_"
TAG="${PTAG}f${CURIOSITYWM_EXPLORE_FRACTION}_${CURIOSITYWM_MASK}_${CURIOSITYWM_REGIONS}"
LOGDIR="${LOGDIR:-runs/dreamer/breakout_${TAG}_s${SEED}}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

mkdir -p "$LOGDIR"
cat > "$LOGDIR/curiositywm_protocol.json" <<JSON
{"protocol": "$PROTOCOL", "preset": "$PRESET", "task": "${SUITE}_breakout", "steps": "$STEPS",
 "envs": $ENVS, "train_ratio": $TRAIN_RATIO, "repeat": $REPEAT, "sticky": "$STICKY", "actions": "$ACTIONS",
 "gray": "$GRAY", "noops": 30, "clip_reward": "False", "explore_fraction": $CURIOSITYWM_EXPLORE_FRACTION,
 "regions": "$CURIOSITYWM_REGIONS", "mask": "$CURIOSITYWM_MASK", "soft_alpha": $CURIOSITYWM_SOFT_ALPHA, "seed": $SEED}
JSON
echo "protocol=$PROTOCOL train_ratio=$TRAIN_RATIO sticky=$STICKY actions=$ACTIONS envs=$ENVS steps=$STEPS"
echo "explore_fraction=$CURIOSITYWM_EXPLORE_FRACTION regions=$CURIOSITYWM_REGIONS mask=$CURIOSITYWM_MASK seed=$SEED -> $LOGDIR"
python "$DREAMER_DIR/dreamerv3/main.py" \
  --logdir "$LOGDIR" \
  --configs "$PRESET" \
  --task "${SUITE}_breakout" \
  --env.${SUITE}.repeat "$REPEAT" \
  --env.${SUITE}.sticky "$STICKY" \
  --env.${SUITE}.actions "$ACTIONS" \
  --env.${SUITE}.gray "$GRAY" \
  --env.${SUITE}.noops 30 \
  --env.${SUITE}.clip_reward False \
  --run.envs "$ENVS" \
  --run.train_ratio "$TRAIN_RATIO" \
  --run.steps "$STEPS" \
  --seed "$SEED"
