#!/usr/bin/env python
"""Contact coverage / diversity of datasets, and contact-vs-free prediction error of a WM.

Examples:
    # coverage + diversity of one or more data dirs
    python scripts/analyze_dataset.py --data runs/pusht/data/explore

    # also latent prediction error on contact vs free-motion transitions
    python scripts/analyze_dataset.py --data runs/eval_data --ckpt runs/pusht/checkpoints/best.pt
"""
import argparse
import json

from oewm.analysis.coverage import dataset_coverage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--ckpt", default=None, help="WM checkpoint for the prediction-error analysis")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-batches", type=int, default=None)
    args = ap.parse_args()

    out = {"coverage": dataset_coverage(args.data).as_dict()}
    if args.ckpt:
        from oewm.analysis.prediction_error import contact_prediction_error
        from oewm.data.dataset import TrajectoryDataset
        from oewm.trainer import load_checkpoint
        from oewm.utils import get_device

        dev = get_device(args.device)
        wm = load_checkpoint(args.ckpt, dev)
        import torch

        m = torch.load(args.ckpt, map_location="cpu", weights_only=False)["cfg"]["model"]
        ds = TrajectoryDataset(args.data, num_hist=m["num_hist"], num_pred=m.get("num_pred", 1), frameskip=m["frameskip"])
        out["prediction_error"] = contact_prediction_error(wm, ds, dev, max_batches=args.max_batches)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
