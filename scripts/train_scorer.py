#!/usr/bin/env python
"""Train the neural action scorer (Finding 2) on logged lookahead scores.

Score logs are written by ``collect_data.py --log-scores`` (or automatically by
``iterative_train.py`` when ``iterative.neural_scorer: true``).

Example:
    python scripts/collect_data.py --config configs/pusht.yaml --log-scores
    python scripts/train_scorer.py --config configs/pusht.yaml
    python scripts/collect_data.py --config configs/pusht.yaml collect.scorer=neural \\
        collect.scorer_ckpt=runs/pusht/checkpoints/scorer/scorer.pt
"""
import argparse
import json
import os

from oewm.exploration.neural_scorer import save_score_net, train_score_net
from oewm.exploration.score_log import load_score_logs
from oewm.utils import get_device, load_config, seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--logs", nargs="+", default=None, help="score-log dir(s) (default: <run_dir>/scorer_logs)")
    ap.add_argument("--out", default=None, help="checkpoint path (default: <run_dir>/checkpoints/scorer/scorer.pt)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.get("seed", 0))
    device = get_device(args.device)
    ns = cfg.get("neural_scorer", {})
    logs = load_score_logs(args.logs or os.path.join(cfg["run_dir"], "scorer_logs"))
    print(f"loaded {len(logs['frames'])} scored states, up to {logs['actions'].shape[1]} candidates each")

    net, metrics = train_score_net(
        logs, action_dim=logs["actions"].shape[-1], img_size=ns.get("img_size", 64), epochs=ns.get("epochs", 20),
        batch_size=ns.get("batch_size", 128), lr=float(ns.get("lr", 3e-4)), device=device, seed=cfg.get("seed", 0),
    )
    out = args.out or os.path.join(cfg["run_dir"], "checkpoints", "scorer", "scorer.pt")
    save_score_net(net, out, metrics)
    print(json.dumps(metrics, indent=2))
    print(f"saved neural action scorer to {out}")


if __name__ == "__main__":
    main()
