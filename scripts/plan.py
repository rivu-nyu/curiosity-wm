#!/usr/bin/env python
"""Evaluate a trained world model with CEM-MPC planning and save rollout GIFs.

Reporting protocol: PushT success over 50 evaluation episodes per seed with a fixed
planner configuration (``plan.*`` in the config). Episode seeds are
``eval_seed_base + seed * 10_000 + episode`` so different training seeds see different,
reproducible evaluation layouts.

Example:
    python scripts/plan.py --config configs/pusht.yaml --ckpt runs/pusht/checkpoints/best.pt
"""
import argparse
import json
import os
import time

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


def evaluate(cfg, wm, device, n_episodes, out_dir, seed=0, n_gifs=3):
    env = make_env(cfg["env"])
    runner = build_runner(cfg, wm, env, device)
    base = cfg["plan"].get("eval_seed_base", 10_000_000)
    results, t0 = [], time.time()
    for ep in range(n_episodes):
        res = runner.run_episode(seed=base + seed * 10_000 + ep, max_steps=cfg["plan"]["max_steps"])
        if ep < n_gifs:
            save_video(res["frames"], os.path.join(out_dir, f"episode{ep}.gif"))
        results.append({"return": res["return"], "length": res["length"], "success": res["success"],
                        "contacts": int(np.sum(np.asarray(res["contacts"]) > 0))})
        print(f"episode {ep}: return={res['return']:.3f} len={res['length']} success={res['success']}")
    env.close()
    summary = {
        "seed": seed,
        "episodes": n_episodes,
        "success_rate": float(np.mean([r["success"] for r in results])),
        "mean_return": float(np.mean([r["return"] for r in results])),
        "std_return": float(np.std([r["return"] for r in results])),
        "eval_seconds": time.time() - t0,
        "per_episode": results,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="evaluation seed (default: config seed)")
    ap.add_argument("--out", default=None, help="output dir (default: <run_dir>/eval)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed = cfg.get("seed", 0) if args.seed is None else args.seed
    seed_everything(seed)
    device = get_device(args.device)
    wm = load_checkpoint(args.ckpt, device)
    n = args.episodes or cfg["plan"]["eval_episodes"]
    summary = evaluate(cfg, wm, device, n, args.out or os.path.join(cfg["run_dir"], "eval"), seed=seed)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2))


if __name__ == "__main__":
    main()
