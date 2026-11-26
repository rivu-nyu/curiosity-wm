"""Frozen observation encoders producing patch tokens ``(B, N, D)``."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoV2Encoder(nn.Module):
    """Pretrained DINOv2 ViT (frozen). Returns normalised patch tokens.

    ``dinov2_vits14`` at 224x224 -> 16x16 = 256 patches of dim 384.
    Weights are downloaded by ``torch.hub`` on first use.
    """

    def __init__(self, name: str = "dinov2_vits14", img_size: int = 224, freeze: bool = True):
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov2", name)
        self.patch_size = self.model.patch_size
        self.img_size = (img_size // self.patch_size) * self.patch_size
        self.emb_dim = self.model.embed_dim
        self.num_patches = (self.img_size // self.patch_size) ** 2
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.frozen = freeze
        if freeze:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) float in [0, 1]."""
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        with torch.set_grad_enabled(not self.frozen and self.training):
            return self.model.forward_features(x)["x_norm_patchtokens"]


class CNNEncoder(nn.Module):
    """Small trainable conv encoder (no downloads) for quick experiments / debugging."""

    def __init__(self, img_size: int = 64, emb_dim: int = 128, **_):
        super().__init__()
        self.img_size = img_size
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
            nn.Conv2d(64, emb_dim, 4, 2, 1), nn.GELU(),
            nn.Conv2d(emb_dim, emb_dim, 3, 1, 1),
        )
        self.emb_dim = emb_dim
        self.num_patches = (img_size // 8) ** 2
        self.frozen = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        h = self.net(x * 2.0 - 1.0)              # (B, D, h, w)
        return h.flatten(2).transpose(1, 2)      # (B, N, D)


def build_encoder(cfg: dict) -> nn.Module:
    name = cfg.get("encoder", "dinov2_vits14")
    if name.startswith("dinov2"):
        return DinoV2Encoder(name, img_size=cfg.get("img_size", 224), freeze=cfg.get("freeze_encoder", True))
    if name == "cnn":
        return CNNEncoder(img_size=cfg.get("img_size", 64), emb_dim=cfg.get("cnn_dim", 128))
    raise ValueError(f"Unknown encoder {name!r}")
