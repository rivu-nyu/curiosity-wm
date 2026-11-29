"""Logs of (state, candidate actions, lookahead scores) used to train the neural action scorer."""
from __future__ import annotations

import glob
import os
from typing import Dict, List

import numpy as np

from ..utils import resize_frame


class ScoreLog:
    """Accumulates one record per action-scorer call and flushes to ``.npz`` chunks."""

    def __init__(self, out_dir: str, img_size: int = 64, chunk_size: int = 2000, prefix: str = "scores"):
        self.out_dir, self.img_size, self.chunk_size, self.prefix = out_dir, img_size, chunk_size, prefix
        self.frames: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.opt: List[np.ndarray] = []
        self.exp: List[np.ndarray] = []
        os.makedirs(out_dir, exist_ok=True)
        self._chunk = len(glob.glob(os.path.join(out_dir, f"{prefix}_*.npz")))

    def add(self, frame: np.ndarray, enc_actions: np.ndarray, opt: np.ndarray, exp: np.ndarray) -> None:
        self.frames.append(resize_frame(frame, self.img_size))
        self.actions.append(np.asarray(enc_actions, dtype=np.float32))
        self.opt.append(np.asarray(opt, dtype=np.float32))
        self.exp.append(np.asarray(exp, dtype=np.float32))
        if len(self.frames) >= self.chunk_size:
            self.flush()

    def flush(self) -> None:
        if not self.frames:
            return
        k = max(len(a) for a in self.actions)
        A = self.actions[0].shape[-1]

        def pad(arrs, tail):
            return np.stack([np.concatenate([a, np.zeros((k - len(a),) + tail, a.dtype)]) for a in arrs])

        np.savez_compressed(
            os.path.join(self.out_dir, f"{self.prefix}_{self._chunk:04d}.npz"),
            frames=np.stack(self.frames).astype(np.uint8),
            actions=pad(self.actions, (A,)),
            opt=pad(self.opt, ()),
            exp=pad(self.exp, ()),
            mask=np.stack([np.arange(k) < len(a) for a in self.actions]),
        )
        self._chunk += 1
        self.frames, self.actions, self.opt, self.exp = [], [], [], []


def load_score_logs(dirs) -> Dict[str, np.ndarray]:
    """Concatenate all score-log chunks (padding candidate sets to a common size)."""
    if isinstance(dirs, str):
        dirs = [dirs]
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "*.npz")))
    if not files:
        raise FileNotFoundError(f"No score logs in {dirs}")
    parts = [dict(np.load(f)) for f in files]
    k = max(p["actions"].shape[1] for p in parts)
    out: Dict[str, List[np.ndarray]] = {key: [] for key in ("frames", "actions", "opt", "exp", "mask")}
    for p in parts:
        extra = k - p["actions"].shape[1]
        out["frames"].append(p["frames"])
        out["actions"].append(np.pad(p["actions"], ((0, 0), (0, extra), (0, 0))))
        for key in ("opt", "exp", "mask"):
            out[key].append(np.pad(p[key], ((0, 0), (0, extra))))
    return {key: np.concatenate(v) for key, v in out.items()}
