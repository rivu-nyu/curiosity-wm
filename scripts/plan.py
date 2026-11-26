#!/usr/bin/env python
"""Evaluate a trained world model with CEM-MPC planning and save rollout GIFs.

Example:
    python scripts/plan.py --config configs/pusht.yaml --ckpt runs/pusht/checkpoints/best.pt
"""
import argparse
import json
import os

import numpy as np

from oewm.envs import make_env
from oewm.planning import CEMPlanner, MPCRunner
from oewm.trainer import load_checkpoint
from oewm.utils import get_device, load_config, save_video, seed_everything


def build_runner(cfg, wm, env, device):
    p = cfg["plan"]
    planner = CEMPlanner(
        wm, env, frameskip=cfg["model"]["frameskip"], horizon=p["horizon"], num_samples=p["num_samples"],
        topk=p["topk"], iters=p["iters"], objective=p["objective"], init_std=p.get("init_std", 0.5), device=device,
    )
    return MPCRunner(planner, img_size=cfg["model"]["img_size"], exec_steps=p.get("exec_steps", 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.get("seed", 0))
    device = get_device(args.device)
    wm = load_checkpoint(args.ckpt, device)
    env = make_env(cfg["env"])
    runner = build_runner(cfg, wm, env, device)

    n = args.episodes or cfg["plan"]["eval_episodes"]
    out_dir = os.path.join(cfg["run_dir"], "eval")
    results = []
    for ep in range(n):
        res = runner.run_episode(seed=10_000 + ep, max_steps=cfg["plan"]["max_steps"])
        save_video(res["frames"], os.path.join(out_dir, f"episode{ep}.gif"))
        results.append({"return": res["return"], "length": res["length"], "success": res["success"]})
        print(f"episode {ep}: return={res['return']:.3f} len={res['length']} success={res['success']}")
    env.close()
    summary = {
        "mean_return": float(np.mean([r["return"] for r in results])),
        "success_rate": float(np.mean([r["success"] for r in results])),
        "episodes": results,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
