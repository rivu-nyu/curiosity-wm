#!/usr/bin/env python
"""Evaluate a trained world model with CEM-MPC planning.

The evaluation protocol is set by ``eval.protocol`` in the config and recorded in results.json:

* ``goal_horizon`` (default for PushT, used for Findings 1-4 and 10): DINO-WM's goal-reaching
  protocol - goals ``eval.goal_horizon`` env steps away (25 = DINO-WM goal_H 5 x frameskip 5),
  replayed from held-out trajectories, success = agent+block within 20 units and angle within
  pi/9. See oewm/evaluation/horizon.py.
* ``env_target``: the full PushT task - plan toward the environment's fixed target pose and
  score gym-pusht's ``is_success`` at the end of the episode.

Example:
    python scripts/plan.py --config configs/pusht.yaml --ckpt runs/pusht/checkpoints/best.pt
    python scripts/plan.py --config configs/pusht.yaml --ckpt ... eval.protocol=env_target
"""
import argparse
import copy
import json
import os
import time

import numpy as np

from oewm.envs import make_env
from oewm.evaluation.horizon import evaluate_goal_protocol, protocol_config
from oewm.planning import CEMPlanner, MPCRunner
from oewm.trainer import load_checkpoint
from oewm.utils import get_device, load_config, save_video, seed_everything


def build_runner(cfg, wm, env, device, planner_overrides=None):
    p = dict(cfg["plan"], **(planner_overrides or {}))
    planner = CEMPlanner(
        wm, env, frameskip=cfg["model"]["frameskip"], horizon=p["horizon"], num_samples=p["num_samples"],
        topk=p["topk"], iters=p["iters"], objective=p["objective"], init_std=p.get("init_std", 0.5), device=device,
    )
    return MPCRunner(planner, img_size=cfg["model"]["img_size"], exec_steps=p.get("exec_steps", 1))


def evaluate_env_target(cfg, runner, n_episodes, out_dir, seed, n_gifs=3):
    """Full PushT task: fixed target pose, gym-pusht ``is_success`` at the end of the episode."""
    base = cfg["plan"].get("eval_seed_base", 10_000_000)
    results = []
    for ep in range(n_episodes):
        res = runner.run_episode(seed=base + seed * 10_000 + ep, max_steps=cfg["plan"]["max_steps"])
        if ep < n_gifs:
            save_video(res["frames"], os.path.join(out_dir, f"episode{ep}.gif"))
        results.append({"return": res["return"], "length": res["length"], "success": res["success"],
                        "contacts": int(np.sum(np.asarray(res["contacts"]) > 0))})
        print(f"episode {ep}: return={res['return']:.3f} len={res['length']} success={res['success']}")
    return {
        "success_rate": float(np.mean([r["success"] for r in results])),
        "mean_return": float(np.mean([r["return"] for r in results])),
        "std_return": float(np.std([r["return"] for r in results])),
        "per_episode": results,
        "protocol_details": {"success": "gym-pusht is_success (target-pose coverage) at episode end",
                             "max_steps": cfg["plan"]["max_steps"], "eval_seed_base": base},
    }


def evaluate(cfg, wm, device, out_dir, seed=0, n_episodes=None):
    pc = protocol_config(cfg)
    env = make_env(cfg["env"])
    t0 = time.time()
    if pc["protocol"] == "goal_horizon":
        runner = build_runner(cfg, wm, env, device, planner_overrides=pc["planner"])
        eval_seed = int(pc["seed"]) + seed          # same goals for every method at a given training seed
        res = evaluate_goal_protocol(runner, cfg, horizons=[int(pc["goal_horizon"])], seed=eval_seed,
                                     episodes=n_episodes)
        r = res[int(pc["goal_horizon"])]
        summary = {"success_rate": r["success_rate"], "mean_return": None, "std_return": None,
                   "per_episode": r.pop("per_episode_success"), "protocol_details": r}
        n = r["episodes"]
    elif pc["protocol"] == "env_target":
        runner = build_runner(cfg, wm, env, device)
        n = int(n_episodes or cfg["plan"]["eval_episodes"])
        summary = evaluate_env_target(cfg, runner, n, out_dir, seed)
        eval_seed = seed
    else:
        raise ValueError(f"unknown eval.protocol {pc['protocol']!r} (goal_horizon | env_target)")
    env.close()
    summary = {"seed": seed, "eval_seed": eval_seed, "eval_protocol": pc["protocol"], "episodes": n,
               "eval_seconds": time.time() - t0, **summary}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="training seed of the model (default: config seed)")
    ap.add_argument("--out", default=None, help="output dir (default: <run_dir>/eval)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed = cfg.get("seed", 0) if args.seed is None else args.seed
    seed_everything(seed)
    device = get_device(args.device)
    wm = load_checkpoint(args.ckpt, device)
    summary = evaluate(copy.deepcopy(cfg), wm, device, args.out or os.path.join(cfg["run_dir"], "eval"),
                       seed=seed, n_episodes=args.episodes)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2))


if __name__ == "__main__":
    main()
