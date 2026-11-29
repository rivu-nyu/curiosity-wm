#!/usr/bin/env python
"""Finding 10: PushT success vs goal horizon (25 / 50 / 100 env steps) and retention.

Uses the same goal-reaching protocol as Finding 1 (``eval`` section of the config,
oewm/evaluation/horizon.py): dataset goals replayed ``H`` env steps ahead, DINO-WM success
test, chunk-level checks. Only the goal horizon changes between rows; every protocol field
(planner horizon, model prediction horizon, execution budget) is written to the CSV.

Example:
    python scripts/eval_horizon.py --config configs/pusht.yaml \\
        --ckpt runs/experiments/pusht_methods/method2_neural_scorer/seed0/checkpoints/iter5/best.pt \\
        --label method2_neural_scorer --seed 0 --out runs/horizon/results.csv
"""
import argparse
import csv
import json
import os

from oewm.envs import make_env
from oewm.evaluation.horizon import evaluate_goal_protocol, protocol_config, retention
from oewm.trainer import load_checkpoint
from oewm.utils import get_device, load_config, seed_everything

from plan import build_runner  # noqa: E402

FIELDS = ["label", "seed", "eval_seed", "goal_horizon_env_steps", "success_rate", "retention", "episodes",
          "goal_source", "planner_horizon_wm_steps", "model_prediction_horizon_env_steps", "exec_steps_wm",
          "budget_env_steps", "success_check", "pos_tol", "angle_tol_rad", "ckpt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", required=True, help="method name written to the results CSV")
    ap.add_argument("--horizons", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--episodes", type=int, default=None, help="default: eval.episodes (50)")
    ap.add_argument("--seed", type=int, default=0, help="training seed of the model")
    ap.add_argument("--out", default="runs/horizon/results.csv")
    ap.add_argument("--device", default="auto")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    pc = protocol_config(cfg)
    seed_everything(args.seed)
    device = get_device(args.device)
    wm = load_checkpoint(args.ckpt, device)
    env = make_env(cfg["env"])
    runner = build_runner(cfg, wm, env, device, planner_overrides=pc["planner"])
    eval_seed = int(pc["seed"]) + args.seed
    res = evaluate_goal_protocol(runner, cfg, horizons=args.horizons, seed=eval_seed, episodes=args.episodes)
    env.close()
    ret = retention(res, min(args.horizons))

    new = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for h, r in res.items():
            w.writerow({**r, "label": args.label, "seed": args.seed, "eval_seed": eval_seed,
                        "retention": ret[h], "ckpt": args.ckpt})
    print(json.dumps({h: {k: v for k, v in r.items() if k != "per_episode_success"} for h, r in res.items()}
                     | {"retention": ret}, indent=2, default=str))


if __name__ == "__main__":
    main()
