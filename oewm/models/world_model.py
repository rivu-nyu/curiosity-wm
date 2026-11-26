"""Latent world model: frozen encoder + action-conditioned ViT predictor (+ reward head).

Following DINO-WM, the action embedding is concatenated to every patch token along the
feature dimension; the prediction loss is applied to the visual part of the tokens only.
A small reward head (optional) maps predicted latents to rewards so the planner can also
maximise reward in environments without a goal image (Atari).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import build_encoder
from .predictor import ViTPredictor


class WorldModel(nn.Module):
    def __init__(self, cfg: dict, action_dim: int):
        """``action_dim`` is the WM action dim (= env action dim x frameskip)."""
        super().__init__()
        m = cfg
        self.num_hist = int(m.get("num_hist", 3))
        self.num_pred = int(m.get("num_pred", 1))
        self.encoder = build_encoder(m)
        self.emb_dim = self.encoder.emb_dim
        self.num_patches = self.encoder.num_patches
        self.action_emb_dim = int(m.get("action_emb_dim", 10))
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, 64), nn.GELU(), nn.Linear(64, self.action_emb_dim)
        )
        self.action_dim = action_dim
        self.predictor = ViTPredictor(
            num_patches=self.num_patches,
            num_frames=self.num_hist,
            dim=self.emb_dim + self.action_emb_dim,
            depth=int(m.get("depth", 6)),
            heads=int(m.get("heads", 16)),
            dropout=float(m.get("dropout", 0.1)),
        )
        self.use_reward_head = bool(m.get("reward_head", False))
        if self.use_reward_head:
            self.reward_head = nn.Sequential(
                nn.LayerNorm(self.emb_dim), nn.Linear(self.emb_dim, 256), nn.GELU(), nn.Linear(256, 1)
            )
        self.reward_weight = float(m.get("reward_weight", 1.0))

    # ------------------------------------------------------------------ encoding
    @staticmethod
    def _to_float(obs: torch.Tensor) -> torch.Tensor:
        """(..., H, W, 3) uint8 -> (..., 3, H, W) float in [0, 1]."""
        return obs.float().div(255.0).movedim(-1, -3)

    def encode_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, T, H, W, 3) uint8 -> (B, T, N, D)."""
        B, T = obs.shape[:2]
        x = self._to_float(obs).flatten(0, 1)
        z = self.encoder(x)
        return z.reshape(B, T, *z.shape[1:])

    def _with_actions(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        a = self.action_encoder(actions)                                   # (B, T, Ae)
        a = a.unsqueeze(2).expand(-1, -1, z.shape[2], -1)                   # (B, T, N, Ae)
        return torch.cat([z, a], dim=-1)

    def predict(self, z_hist: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """One-step prediction for every frame in the history window.

        z_hist: (B, T, N, D), actions: (B, T, A) -> (B, T, N, D) predictions of frames 1..T.
        """
        out = self.predictor(self._with_actions(z_hist, actions))
        return out[..., : self.emb_dim]

    def predict_reward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (..., N, D) -> (...) reward."""
        return self.reward_head(z.mean(dim=-2)).squeeze(-1)

    # ------------------------------------------------------------------ training
    def loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        obs, actions = batch["obs"], batch["actions"]
        H = self.num_hist
        with torch.no_grad() if getattr(self.encoder, "frozen", False) else torch.enable_grad():
            z = self.encode_obs(obs)                                       # (B, H+P, N, D)
        z_src, z_tgt = z[:, :H], z[:, 1 : H + 1]
        pred = self.predict(z_src, actions[:, :H])
        target = z_tgt.detach() if getattr(self.encoder, "frozen", False) else z_tgt
        losses = {"pred_loss": F.mse_loss(pred, target)}
        total = losses["pred_loss"]
        if self.use_reward_head and "rewards" in batch:
            r_tgt = batch["rewards"][:, :H]
            r_pred = self.predict_reward(pred)
            r_true = self.predict_reward(target)
            losses["reward_loss"] = F.mse_loss(r_pred, r_tgt) + F.mse_loss(r_true, r_tgt)
            total = total + self.reward_weight * losses["reward_loss"]
        losses["loss"] = total
        return losses

    # ------------------------------------------------------------------ imagination
    @torch.no_grad()
    def rollout(self, z_hist: torch.Tensor, actions: torch.Tensor, hist_actions: Optional[torch.Tensor] = None):
        """Autoregressive open-loop rollout.

        z_hist:  (B, h, N, D) latest ``h <= num_hist`` observed latents.
        actions: (B, T, A) future WM actions; actions[:, 0] is applied at the last observed frame.
        hist_actions: (B, h-1, A) actions taken between the history frames (zeros if None).
        Returns predicted latents (B, T, N, D) for the T future frames.
        """
        B, h = z_hist.shape[:2]
        if hist_actions is None:
            hist_actions = torch.zeros(B, h - 1, actions.shape[-1], device=actions.device)
        zs, acts = z_hist, hist_actions
        preds = []
        for t in range(actions.shape[1]):
            acts_t = torch.cat([acts, actions[:, t : t + 1]], dim=1)[:, -self.num_hist :]
            zs_t = zs[:, -self.num_hist :]
            nxt = self.predict(zs_t, acts_t)[:, -1:]
            preds.append(nxt)
            zs = torch.cat([zs, nxt], dim=1)
            acts = acts_t
        return torch.cat(preds, dim=1)
