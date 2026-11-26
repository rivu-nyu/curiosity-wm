"""ViT latent dynamics predictor with frame-level causal attention (DINO-WM style).

Input: tokens for ``T`` frames x ``N`` patches. A token in frame ``t`` may attend to every
patch of frames ``<= t``; the output at frame ``t`` is the prediction of frame ``t + 1``.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def frame_causal_mask(num_frames: int, num_patches: int, device=None) -> torch.Tensor:
    """Boolean mask (True = *blocked*) of shape (T*N, T*N)."""
    f = torch.arange(num_frames, device=device).repeat_interleave(num_patches)
    return f[None, :] > f[:, None]


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class ViTPredictor(nn.Module):
    def __init__(
        self,
        num_patches: int,
        num_frames: int,
        dim: int,
        depth: int = 6,
        heads: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        # attention dim must be divisible by heads; project if needed
        self.inner = ((dim + heads - 1) // heads) * heads
        self.proj_in = nn.Identity() if self.inner == dim else nn.Linear(dim, self.inner)
        self.proj_out = nn.Identity() if self.inner == dim else nn.Linear(self.inner, dim)
        self.num_patches, self.num_frames = num_patches, num_frames
        self.pos = nn.Parameter(torch.zeros(1, num_frames * num_patches, self.inner))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(self.inner, heads, mlp_ratio, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(self.inner)
        self.register_buffer("mask", frame_causal_mask(num_frames, num_patches), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, N, dim) with T <= num_frames -> (B, T, N, dim)."""
        B, T, N, D = x.shape
        h = self.proj_in(x.reshape(B, T * N, D)) + self.pos[:, : T * N]
        mask = self.mask[: T * N, : T * N]
        for blk in self.blocks:
            h = blk(h, mask)
        return self.proj_out(self.norm(h)).reshape(B, T, N, D)
