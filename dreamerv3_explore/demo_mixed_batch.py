#!/usr/bin/env python
"""Stand-alone demo of the mixed exploration batch on Gymnasium Atari (no DreamerV3 needed).

Runs ``--envs`` Breakout instances; policy envs use a placeholder (random) policy, the rest
use the exploration modes. Reports per-mode return and region pixel-change statistics and
optionally saves a GIF per mode.

    python -m dreamerv3_explore.demo_mixed_batch --envs 32 --steps 500 --gif-dir runs/dreamer_demo
"""
from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np

from .mixed_batch import REGIONS, MixedBatchActor, assign_modes, region_pixel_change


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="ALE/Breakout-v5")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gif-dir", default=None)
    ap.add_argument("--regions", default="nohud", choices=["nohud", "hud", "whole"])
    ap.add_argument("--explore-fraction", type=float, default=None)
    args = ap.parse_args()

    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    envs = [gym.make(args.game, frameskip=4, repeat_action_probability=0.0, full_action_space=True)
            for _ in range(args.envs)]
    modes = assign_modes(args.envs, explore_fraction=args.explore_fraction, regions=args.regions)
    actor = MixedBatchActor(envs, modes, repeat=4, seed=args.seed)
    obs = [e.reset(seed=args.seed + i)[0] for i, e in enumerate(envs)]
    rng = np.random.default_rng(args.seed)

    returns = defaultdict(float)
    change = defaultdict(lambda: defaultdict(float))
    frames = {m: [] for m in set(modes)}
    first_of_mode = {m: modes.index(m) for m in set(modes)}

    for t in range(args.steps):
        policy_actions = rng.integers(18, size=args.envs)  # placeholder for the DreamerV3 actor
        actions = actor(policy_actions)
        for i, (env, a) in enumerate(zip(envs, actions)):
            nxt, r, term, trunc, _ = env.step(int(a))
            returns[modes[i]] += r
            for reg in REGIONS:
                change[modes[i]][reg] += region_pixel_change(obs[i], nxt, reg)
            if args.gif_dir and i == first_of_mode[modes[i]]:
                frames[modes[i]].append(nxt)
            obs[i] = env.reset()[0] if (term or trunc) else nxt

    counts = {m: modes.count(m) for m in set(modes)}
    print(f"{'mode':8s} {'#envs':>5s} {'return/env':>10s} " + " ".join(f"{r + '_chg':>10s}" for r in REGIONS))
    for m in ["policy", "random", "middle", "lower", "upper", "full"]:
        if m not in counts:
            continue
        n = counts[m] * args.steps
        print(f"{m:8s} {counts[m]:5d} {returns[m] / counts[m]:10.2f} "
              + " ".join(f"{change[m][r] / n:10.3f}" for r in REGIONS))

    if args.gif_dir:
        import imageio

        os.makedirs(args.gif_dir, exist_ok=True)
        for m, fr in frames.items():
            imageio.mimsave(os.path.join(args.gif_dir, f"{m}.gif"), fr[:300], duration=1 / 30, loop=0)
        print(f"saved GIFs to {args.gif_dir}")


if __name__ == "__main__":
    main()
