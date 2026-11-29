#!/usr/bin/env python
"""Method 1, step 1: collect optimal + suboptimal (exploratory) trajectories online.

Example:
    python scripts/collect_data.py --config configs/pusht.yaml
    python scripts/collect_data.py --config configs/atari_breakout.yaml collect.n_episodes=20
"""
import argparse
import json
import os

from oewm.data import ExplorationCollector
from oewm.envs import make_env
from oewm.utils import load_config, save_config, seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="output dir (default: <run_dir>/data/explore)")
    ap.add_argument("--log-scores", action="store_true",
                    help="log lookahead scores to <run_dir>/scorer_logs for training the neural scorer")
    ap.add_argument("overrides", nargs="*", help="config overrides, e.g. collect.n_episodes=10")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.get("seed", 0))
    out = args.out or os.path.join(cfg["run_dir"], "data", "explore")
    save_config(cfg, os.path.join(cfg["run_dir"], "config.yaml"))

    env = make_env(cfg["env"])
    collector = ExplorationCollector(env, cfg, seed=cfg.get("seed", 0))
    if args.log_scores:
        collector.enable_score_logging(os.path.join(cfg["run_dir"], "scorer_logs"),
                                       img_size=cfg.get("neural_scorer", {}).get("img_size", 64))
    stats = collector.run(out, cfg["collect"]["n_episodes"], start_seed=cfg.get("seed", 0))
    env.close()

    summary = {k: v for k, v in stats.items() if k != "returns"}
    summary["mean_return"] = sum(stats["returns"]) / max(len(stats["returns"]), 1)
    print(json.dumps(summary, indent=2))
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
