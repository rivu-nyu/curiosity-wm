"""Random Network Distillation (Burda et al., 2018) as an intrinsic reward (Finding 4 baseline).

A fixed, randomly initialised *target* CNN embeds frames; a *predictor* CNN is trained to
match it on frames the agent has actually visited. The prediction error on a candidate
next frame is the novelty bonus: high for rarely-seen states, low for familiar ones.

The reward plugs into the action scorer with the standard signature
``fn(prev_obs, obs, reward, info) -> float``; the collector calls :meth:`observe` on every
executed frame and :meth:`update` periodically to train the predictor online.
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _cnn(out_dim: int, size: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(1, 32, 8, 4), nn.LeakyReLU(),
        nn.Conv2d(32, 64, 4, 2), nn.LeakyReLU(),
        nn.Conv2d(64, 64, 3, 1), nn.LeakyReLU(),
        nn.Flatten(),
        nn.LazyLinear(out_dim),
    )


class RNDReward:
    def __init__(self, img_size: int = 64, emb_dim: int = 128, lr: float = 1e-4, buffer_size: int = 5000,
                 batch_size: int = 64, update_every: int = 32, updates_per_call: int = 4,
                 device: str = "cpu", seed: int = 0):
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.size = img_size
        self.target = _cnn(emb_dim, img_size).to(self.device)
        self.predictor = nn.Sequential(_cnn(256, img_size), nn.ReLU(), nn.Linear(256, emb_dim)).to(self.device)
        with torch.no_grad():  # materialise lazy layers
            dummy = torch.zeros(1, 1, img_size, img_size, device=self.device)
            self.target(dummy), self.predictor(dummy)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.predictor.parameters(), lr=lr)
        self.buffer: List[np.ndarray] = []
        self.buffer_size, self.batch_size = buffer_size, batch_size
        self.update_every, self.updates_per_call = update_every, updates_per_call
        self.rng = np.random.default_rng(seed)
        self._since_update = 0
        # running statistics for observation and reward normalisation
        self.obs_mean, self.obs_var, self.obs_count = 0.0, 1.0, 1e-4
        self.err_var, self.err_count = 1.0, 1e-4
        self.__name__ = "rnd"

    # ------------------------------------------------------------------ preprocessing
    def _prep(self, frames: np.ndarray) -> torch.Tensor:
        """(B, H, W, 3) uint8 -> (B, 1, S, S) normalised float."""
        x = torch.as_tensor(np.asarray(frames), device=self.device).float().mean(-1, keepdim=True)
        x = x.permute(0, 3, 1, 2) / 255.0
        x = F.interpolate(x, size=(self.size, self.size), mode="area")
        return ((x - self.obs_mean) / np.sqrt(self.obs_var + 1e-8)).clamp(-5, 5)

    def _update_obs_stats(self, frame: np.ndarray) -> None:
        v = frame.astype(np.float32).mean(-1) / 255.0
        bm, bv, n = float(v.mean()), float(v.var()), 1.0
        delta, tot = bm - self.obs_mean, self.obs_count + n
        self.obs_mean += delta * n / tot
        self.obs_var = (self.obs_var * self.obs_count + bv * n + delta ** 2 * self.obs_count * n / tot) / tot
        self.obs_count = tot

    # ------------------------------------------------------------------ reward
    @torch.no_grad()
    def error(self, frames: np.ndarray) -> np.ndarray:
        x = self._prep(frames)
        return ((self.predictor(x) - self.target(x)) ** 2).mean(-1).cpu().numpy()

    def __call__(self, prev, obs, reward, info) -> float:
        e = float(self.error(obs[None])[0])
        return e / np.sqrt(self.err_var + 1e-8)

    # ------------------------------------------------------------------ online training
    def observe(self, obs: np.ndarray) -> None:
        self._update_obs_stats(obs)
        if len(self.buffer) < self.buffer_size:
            self.buffer.append(obs)
        else:
            self.buffer[int(self.rng.integers(self.buffer_size))] = obs
        self._since_update += 1
        if self._since_update >= self.update_every:
            self.update()

    def update(self) -> float:
        self._since_update = 0
        if len(self.buffer) < 2:
            return float("nan")
        loss_val = 0.0
        for _ in range(self.updates_per_call):
            idx = self.rng.choice(len(self.buffer), size=min(self.batch_size, len(self.buffer)), replace=False)
            x = self._prep(np.stack([self.buffer[i] for i in idx]))
            loss = ((self.predictor(x) - self.target(x)) ** 2).mean(-1)
            self.opt.zero_grad()
            loss.mean().backward()
            self.opt.step()
            loss_val = float(loss.mean())
            # track error variance for reward normalisation
            bv, n = float(loss.detach().var()) + float(loss.detach().mean()) ** 2, len(idx)
            tot = self.err_count + n
            self.err_var = (self.err_var * self.err_count + bv * n) / tot
            self.err_count = tot
        return loss_val
