#!/usr/bin/env python
"""Method 1, step 2: train the latent world model on the collected trajectories.

Example:
    python scripts/train_wm.py --config configs/pusht.yaml
    python scripts/train_wm.py --config configs/pusht.yaml --data runs/pusht/data/explore train.epochs=50
"""
import argparse
import os

from oewm.trainer import build_datasets, build_world_model, train_world_model
from oewm.utils import get_device, load_config, save_config, seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", nargs="+", default=None, help="trajectory dir(s) (default: <run_dir>/data/*)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.get("seed", 0))
    device = get_device(args.device)
    data_root = os.path.join(cfg["run_dir"], "data")
    data_dirs = args.data or sorted(os.path.join(data_root, d) for d in os.listdir(data_root)
                                    if os.path.isdir(os.path.join(data_root, d)))
    out_dir = os.path.join(cfg["run_dir"], "checkpoints")
    save_config(cfg, os.path.join(cfg["run_dir"], "config.yaml"))

    train_set, val_set = build_datasets(data_dirs, cfg)
    print(f"train windows: {len(train_set)} | val windows: {len(val_set) if val_set else 0} | "
          f"wm action dim: {train_set.wm_action_dim} | device: {device}")
    wm = build_world_model(cfg, train_set.wm_action_dim, device)
    n_params = sum(p.numel() for p in wm.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_params / 1e6:.2f}M")
    train_world_model(wm, train_set, val_set, cfg, out_dir, device)
    print(f"checkpoints saved to {out_dir}")


if __name__ == "__main__":
    main()
