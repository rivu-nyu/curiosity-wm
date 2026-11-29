"""Neural action scorer (Finding 2: "Method 2 + neural action scorer").

The lookahead :class:`~oewm.exploration.action_scorer.ActionScorer` evaluates every
candidate by simulating it, which is expensive and only sees one step ahead. The neural
scorer is a learned network ``f(frame, action) -> (optimal score, exploration score)``
distilled from logged lookahead scores (:mod:`oewm.exploration.score_log`).

At collection time :class:`NeuralActionScorer` scores a *large* candidate set with the
network and verifies only the top-k proposals per head with real lookahead
(``verify_topk = 0`` gives a purely learned scorer). It is a drop-in replacement for
``ActionScorer`` and keeps logging the verified scores, so the scorer keeps improving
across Method 2 iterations.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import resize_frame
from .action_scorer import ActionScorer, ScoredActions


class ScoreNet(nn.Module):
    """Frame encoder + action encoder -> two scores per candidate."""

    def __init__(self, action_dim: int, img_size: int = 64, hidden: int = 256):
        super().__init__()
        self.img_size = img_size
        self.action_dim = action_dim
        self.frame_enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(128 * 16, hidden), nn.GELU(),
        )
        self.action_enc = nn.Sequential(nn.Linear(action_dim, 64), nn.GELU(), nn.Linear(64, 64))
        self.head = nn.Sequential(nn.Linear(hidden + 64, hidden), nn.GELU(), nn.Linear(hidden, 2))

    def forward(self, frames: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """frames: (B, H, W, 3) uint8, actions: (B, K, A) -> (B, K, 2) [optimal, explore]."""
        x = frames.float().div(255.0).permute(0, 3, 1, 2) * 2.0 - 1.0
        if x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="area")
        h = self.frame_enc(x)                                          # (B, Hd)
        a = self.action_enc(actions)                                   # (B, K, 64)
        h = h.unsqueeze(1).expand(-1, a.shape[1], -1)
        return self.head(torch.cat([h, a], dim=-1))


def listwise_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, tau: float = 1.0,
                  mse_weight: float = 0.1) -> torch.Tensor:
    """ListNet-style ranking loss over each candidate set + small MSE on standardised scores.

    pred, target: (B, K); mask: (B, K) bool (False = padding).
    """
    neg = torch.finfo(pred.dtype).min / 4
    m = mask.float()
    cnt = m.sum(-1, keepdim=True).clamp_min(1)
    mu = (target * m).sum(-1, keepdim=True) / cnt
    sd = (((target - mu) ** 2 * m).sum(-1, keepdim=True) / cnt).sqrt().clamp_min(1e-6)
    z = (target - mu) / sd
    p_t = F.softmax(torch.where(mask, z / tau, torch.full_like(z, neg)), dim=-1)
    logp = F.log_softmax(torch.where(mask, pred, torch.full_like(pred, neg)), dim=-1)
    rank = -(p_t * logp * m).sum(-1).mean()
    mse = (((pred - z) ** 2) * m).sum() / m.sum().clamp_min(1)
    return rank + mse_weight * mse


def train_score_net(logs: Dict[str, np.ndarray], action_dim: int, img_size: int = 64, epochs: int = 20,
                    batch_size: int = 128, lr: float = 3e-4, val_fraction: float = 0.1, device="cpu",
                    seed: int = 0, log_fn=print) -> tuple:
    """Fit a ScoreNet on logged lookahead scores; returns (net, metrics)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(logs["frames"])
    perm = rng.permutation(n)
    n_val = int(n * val_fraction) if n > 10 else 0
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    net = ScoreNet(action_dim, img_size).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    T = lambda key, idx: torch.as_tensor(logs[key][idx], device=device)

    def batch_loss(idx):
        out = net(T("frames", idx), T("actions", idx).float())
        mask = T("mask", idx).bool()
        return (listwise_loss(out[..., 0], T("opt", idx).float(), mask)
                + listwise_loss(out[..., 1], T("exp", idx).float(), mask)), out, mask

    metrics = {}
    for ep in range(1, epochs + 1):
        net.train()
        rng.shuffle(tr_idx)
        tot, nb = 0.0, 0
        for s in range(0, len(tr_idx), batch_size):
            loss, _, _ = batch_loss(tr_idx[s:s + batch_size])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        metrics = {"epoch": ep, "train_loss": tot / max(nb, 1)}
        if n_val:
            metrics.update(evaluate_score_net(net, {k: v[val_idx] for k, v in logs.items()}, device))
        log_fn(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()))
    return net, metrics


@torch.no_grad()
def evaluate_score_net(net: ScoreNet, logs: Dict[str, np.ndarray], device="cpu") -> Dict[str, float]:
    """Top-1 agreement with the lookahead scorer (optimal and exploratory heads)."""
    net.eval()
    out = net(torch.as_tensor(logs["frames"], device=device),
              torch.as_tensor(logs["actions"], device=device).float()).cpu().numpy()
    mask = logs["mask"].astype(bool)
    res = {}
    for h, key in enumerate(("opt", "exp")):
        pred = np.where(mask, out[..., h], -np.inf).argmax(-1)
        tgt = np.where(mask, logs[key], -np.inf).argmax(-1)
        res[f"val_top1_{key}"] = float((pred == tgt).mean())
    return res


def save_score_net(net: ScoreNet, path: str, metrics: Optional[dict] = None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"state": net.state_dict(), "action_dim": net.action_dim, "img_size": net.img_size,
                "metrics": metrics or {}}, path)


def load_score_net(path: str, device="cpu") -> ScoreNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ScoreNet(ck["action_dim"], ck["img_size"]).to(device)
    net.load_state_dict(ck["state"])
    net.eval()
    return net


class NeuralActionScorer(ActionScorer):
    """Learned proposal + (optional) lookahead verification. Drop-in for ``ActionScorer``."""

    def __init__(self, *args, net: ScoreNet, n_proposals: int = 64, verify_topk: int = 4, device="cpu", **kw):
        super().__init__(*args, **kw)
        self.net = net.to(device).eval()
        self.n_proposals = n_proposals
        self.verify_topk = verify_topk
        self.device = torch.device(device)

    @torch.no_grad()
    def predict(self, actions: List) -> np.ndarray:
        frame = resize_frame(self.env.last_obs, self.net.img_size)[None]
        acts = np.stack([self.env.encode_action(a) for a in actions])[None]
        out = self.net(torch.as_tensor(frame, device=self.device),
                       torch.as_tensor(acts, device=self.device).float())
        return out[0].cpu().numpy()                                    # (K, 2)

    def select(self) -> ScoredActions:
        n_base = self.n_candidates
        self.n_candidates = self.n_proposals
        try:
            cands = self.candidates()
        finally:
            self.n_candidates = n_base
        pred = self.predict(cands)
        if self.verify_topk <= 0:
            oi = int(np.argmax(pred[:, 0]))
            e = pred[:, 1].copy()
            e[oi] = -np.inf
            ei = int(np.argmax(e)) if len(cands) > 1 else oi
            return ScoredActions(cands, pred[:, 0], pred[:, 1], oi, ei)
        k = min(self.verify_topk, len(cands))
        top = set(np.argsort(-pred[:, 0])[:k]) | set(np.argsort(-pred[:, 1])[:k])
        # one random candidate keeps the verified set (and the logs) from collapsing
        top.add(int(self.rng.integers(len(cands))))
        return self.score([cands[i] for i in sorted(top)])
