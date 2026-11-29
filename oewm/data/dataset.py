"""Trajectory dataset producing DINO-WM style training windows.

Each sample contains ``num_hist + num_pred`` observations sampled every ``frameskip`` env
steps, together with the ``frameskip`` env actions between consecutive frames concatenated
into one WM action (as in DINO-WM).
"""
from __future__ import annotations

import glob
import os
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class TrajectoryDataset(Dataset):
    def __init__(
        self,
        data_dirs: Sequence[str] | str,
        num_hist: int = 3,
        num_pred: int = 1,
        frameskip: int = 1,
        kinds: Optional[Sequence[str]] = None,
        files: Optional[List[str]] = None,
    ):
        if isinstance(data_dirs, str):
            data_dirs = [data_dirs]
        if files is None:
            files = sorted(f for d in data_dirs for f in glob.glob(os.path.join(d, "*.npz")))
        if not files:
            raise FileNotFoundError(f"No .npz trajectories found in {list(data_dirs)}")
        self.num_hist, self.num_pred, self.frameskip = num_hist, num_pred, frameskip
        self.span = (num_hist + num_pred - 1) * frameskip  # env steps covered by one sample

        self.trajs = []
        self.index = []
        for f in files:
            with np.load(f, allow_pickle=False) as z:
                kind = str(z["kind"]) if "kind" in z else "optimal"
                if kinds is not None and kind not in kinds:
                    continue
                obs, acts, rews = z["obs"], z["actions"], z["rewards"]
                contacts = z["contacts"].astype(np.float32) if "contacts" in z else np.zeros(len(acts), np.float32)
                states = (z["states"].astype(np.float32) if "states" in z and len(z["states"]) == len(acts) + 1
                          else np.full((len(acts) + 1, 5), np.nan, np.float32))
            T = len(acts)
            if T < self.span + frameskip:
                continue
            ti = len(self.trajs)
            self.trajs.append((obs, acts, rews, contacts, states))
            for s in range(0, T - self.span - frameskip + 1):
                self.index.append((ti, s))
        if not self.index:
            raise ValueError(
                "No trajectory is long enough for the requested window; "
                "reduce num_hist/frameskip or collect longer trajectories."
            )
        self.action_dim = self.trajs[0][1].shape[-1]

    @property
    def wm_action_dim(self) -> int:
        return self.action_dim * self.frameskip

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i):
        ti, s = self.index[i]
        obs, acts, rews, contacts, states = self.trajs[ti]
        L = self.num_hist + self.num_pred
        fs = self.frameskip
        frames = obs[s : s + L * fs : fs]                         # (L, H, W, 3)
        a = acts[s : s + L * fs].reshape(L, fs * self.action_dim)  # (L, fs*A)
        r = rews[s : s + L * fs].reshape(L, fs).sum(-1)            # reward obtained after each frame
        c = contacts[s : s + L * fs].reshape(L, fs).sum(-1)        # contacts during transition k -> k+1
        st = states[s : s + L * fs : fs]                           # (L, 5) state of each frame
        return {
            "contacts": torch.from_numpy(np.ascontiguousarray(c)).float(),
            "states": torch.from_numpy(np.ascontiguousarray(st)).float(),
            "obs": torch.from_numpy(np.ascontiguousarray(frames)),
            "actions": torch.from_numpy(np.ascontiguousarray(a)).float(),
            "rewards": torch.from_numpy(np.ascontiguousarray(r)).float(),
        }


def split_files(data_dirs: Sequence[str] | str, val_fraction: float = 0.1, seed: int = 0):
    """Split trajectory files into train/val *by episode* to avoid leakage."""
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]
    files = sorted(f for d in data_dirs for f in glob.glob(os.path.join(d, "*.npz")))
    episodes = sorted({os.path.basename(f).split("_")[0] + os.path.dirname(f) for f in files})
    rng = np.random.default_rng(seed)
    rng.shuffle(episodes)
    n_val = max(1, int(len(episodes) * val_fraction)) if len(episodes) > 1 else 0
    val_eps = set(episodes[:n_val])
    key = lambda f: os.path.basename(f).split("_")[0] + os.path.dirname(f)
    train = [f for f in files if key(f) not in val_eps]
    val = [f for f in files if key(f) in val_eps]
    return train, val
