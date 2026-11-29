#!/usr/bin/env python
"""Convert the DINO-WM PushT dataset (offline expert / random data) to CuriosityWM .npz files.

Expected layout (as released with DINO-WM; adjust the file names below if your copy differs):

    <root>/states.pth          (N, T, 5)  agent_x, agent_y, block_x, block_y, block_angle
    <root>/abs_actions.pth     (N, T, 2)  absolute pusher targets in workspace units [0, 512]
    <root>/seq_lengths.pkl     list[int]  valid length of each episode
    <root>/obses/episode_XXX.pth  (T, H, W, 3) uint8 frames

Contacts are not stored in that dataset, so a *proxy* is written: a transition counts as a
contact transition if the block moved (position change > --move-eps or angle change >
--angle-eps). In PushT the block only moves when pushed, so this marks every transition
where the pusher displaced the object.

Example:
    python scripts/convert_dino_wm_pusht.py --root data/pusht_noise/train --out runs/offline_expert/data/expert
    python scripts/train_wm.py --config configs/pusht.yaml --data runs/offline_expert/data/expert run_dir=runs/offline_expert
"""
import argparse
import os
import pickle

import numpy as np
import torch
from tqdm import tqdm

from oewm.utils import resize_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--actions-file", default="abs_actions.pth")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--move-eps", type=float, default=0.5, help="workspace units")
    ap.add_argument("--angle-eps", type=float, default=1e-3, help="radians")
    ap.add_argument("--kind", default="expert")
    args = ap.parse_args()

    states = torch.load(os.path.join(args.root, "states.pth"), map_location="cpu").float().numpy()
    actions = torch.load(os.path.join(args.root, args.actions_file), map_location="cpu").float().numpy()
    with open(os.path.join(args.root, "seq_lengths.pkl"), "rb") as f:
        lengths = list(pickle.load(f))
    n = len(lengths) if args.max_episodes is None else min(args.max_episodes, len(lengths))
    os.makedirs(args.out, exist_ok=True)

    total, hits = 0, 0
    for i in tqdm(range(n), desc="convert"):
        T = int(lengths[i])
        frames = torch.load(os.path.join(args.root, "obses", f"episode_{i:03d}.pth"), map_location="cpu")
        frames = np.asarray(frames)[:T]
        if frames.dtype != np.uint8:
            frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8) if frames.max() <= 1.0 else frames.astype(np.uint8)
        if frames.shape[1] == 3:                       # (T, 3, H, W) -> (T, H, W, 3)
            frames = frames.transpose(0, 2, 3, 1)
        st = states[i, :T]
        acts = actions[i, :T - 1]                      # action t moves frame t -> t+1
        d_pos = np.linalg.norm(np.diff(st[:, 2:4], axis=0), axis=-1)
        d_ang = np.abs(np.angle(np.exp(1j * np.diff(st[:, 4]))))
        contacts = ((d_pos > args.move_eps) | (d_ang > args.angle_eps)).astype(np.int16)
        np.savez_compressed(
            os.path.join(args.out, f"ep{i:05d}_opt.npz"),
            obs=np.stack([resize_frame(f, args.img_size) for f in frames]).astype(np.uint8),
            actions=((acts / 256.0) - 1.0).astype(np.float32),   # same normalisation as PushTEnv
            rewards=np.zeros(T - 1, np.float32),
            contacts=contacts,
            states=st.astype(np.float32),
            kind=np.asarray(args.kind),
        )
        total += len(contacts)
        hits += int(contacts.sum())
    print(f"converted {n} episodes, {total} transitions, contact-proxy coverage {hits / max(total, 1):.3f}")


if __name__ == "__main__":
    main()
