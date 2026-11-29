#!/usr/bin/env python
"""Finding 5: object-dynamics prediction error of several world models on one held-out set.

1. A pose probe is trained on ground-truth latents of --probe-data (once; with the frozen
   DINOv2 encoder all models share the latent space, so the same probe is reused).
2. Each checkpoint predicts one step ahead on --eval-data; the probe decodes the predicted
   object pose on contact transitions.

Example:
    python scripts/eval_dynamics.py --probe-data runs/heldout/probe --eval-data runs/heldout/eval \\
        --ckpt offline_random=runs/.../offline_random/seed0/checkpoints/best.pt \\
               collision=runs/.../collision/seed0/checkpoints/iter5/best.pt \\
        --out runs/dynamics/results.csv
"""
import argparse
import csv
import json
import os

import torch

from oewm.analysis.pose_probe import dynamics_errors, load_probe, save_probe, train_pose_probe
from oewm.data.dataset import TrajectoryDataset
from oewm.trainer import load_checkpoint
from oewm.utils import get_device, seed_everything


def dataset_for(ckpt_path, data):
    m = torch.load(ckpt_path, map_location="cpu", weights_only=False)["cfg"]["model"]
    return TrajectoryDataset(data, num_hist=m["num_hist"], num_pred=m.get("num_pred", 1), frameskip=m["frameskip"]), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="label=path pairs")
    ap.add_argument("--probe-data", nargs="+", required=True)
    ap.add_argument("--eval-data", nargs="+", required=True)
    ap.add_argument("--probe", default="runs/dynamics/pose_probe.pt", help="probe checkpoint (reused if present)")
    ap.add_argument("--probe-epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--out", default="runs/dynamics/results.csv")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    pairs = [c.split("=", 1) for c in args.ckpt]
    rows = []
    shared_probe = None
    for label, path in pairs:
        wm = load_checkpoint(path, device)
        frozen = getattr(wm.encoder, "frozen", False)
        if frozen and shared_probe is None:
            if os.path.exists(args.probe):
                shared_probe = load_probe(args.probe, device)
            else:
                shared_probe = train_pose_probe(wm, dataset_for(path, args.probe_data)[0], device, args.probe_epochs)
                save_probe(shared_probe, args.probe)
        probe = shared_probe if frozen else train_pose_probe(wm, dataset_for(path, args.probe_data)[0], device,
                                                            args.probe_epochs)
        res = dynamics_errors(wm, probe, dataset_for(path, args.eval_data)[0], device, max_batches=args.max_batches)
        rows.append({"label": label, "seed": args.seed, **res, "shared_probe": frozen, "ckpt": path})
        print(label, json.dumps(res))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
