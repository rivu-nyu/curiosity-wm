"""Object-dynamics prediction error via a pose probe (Finding 5).

To compare *physical* prediction accuracy across world models we need object poses from
latents. A **pose probe** ``latent -> (x, y, cos θ, sin θ)`` of the object is trained on
*ground-truth* encoder latents of a probe split, and then applied to the world model's
*predicted* latents on a common held-out evaluation set.

With the frozen DINOv2 encoder every world model shares the same latent space, so one
probe is trained once and reused for all models (a consistent pose-estimation procedure).
For a trainable encoder, a probe is trained per model on that model's encoder.

Metrics on contact transitions (object touched during the predicted transition):

* contact position error - |p̂ - p| / workspace width (reported in %)
* contact rotation error - |θ̂ - θ| in degrees
* normalised displacement error - |(p̂ - p_prev) - (p - p_prev)| / |p - p_prev|, only where
  the object actually moved by at least ``min_disp`` workspace units
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..models.world_model import WorldModel

WORKSPACE = 512.0


class PoseProbe(nn.Module):
    def __init__(self, num_patches: int, dim: int, hidden: int = 512, per_patch: int = 16):
        super().__init__()
        self.num_patches, self.dim, self.per_patch = num_patches, dim, per_patch
        self.reduce = nn.Linear(dim, per_patch)          # keeps spatial layout (patch order)
        self.mlp = nn.Sequential(nn.LayerNorm(num_patches * per_patch),
                                 nn.Linear(num_patches * per_patch, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 4))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (..., N, D) -> (..., 4) = (x/W, y/W, cos θ, sin θ)."""
        h = self.reduce(z).flatten(-2)
        return self.mlp(h)

    @staticmethod
    def decode(out: torch.Tensor):
        xy = out[..., :2] * WORKSPACE
        theta = torch.atan2(out[..., 3], out[..., 2])
        return xy, theta


def _pose_target(states: torch.Tensor) -> torch.Tensor:
    """states (..., 5) -> (..., 4) probe target."""
    return torch.cat([states[..., 2:4] / WORKSPACE, torch.cos(states[..., 4:5]), torch.sin(states[..., 4:5])], -1)


def train_pose_probe(wm: WorldModel, dataset, device, epochs: int = 10, batch_size: int = 32, lr: float = 1e-3,
                     log_fn=print) -> PoseProbe:
    probe = PoseProbe(wm.num_patches, wm.emb_dim).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    wm.eval()
    for ep in range(1, epochs + 1):
        tot, n = 0.0, 0
        for batch in loader:
            st = batch["states"].to(device)
            ok = torch.isfinite(st).all(-1)
            if not ok.any():
                continue
            with torch.no_grad():
                z = wm.encode_obs(batch["obs"].to(device))                    # (B, L, N, D)
            loss = ((probe(z[ok]) - _pose_target(st[ok])) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, n = tot + loss.item(), n + 1
        log_fn(f"pose probe epoch {ep}: mse {tot / max(n, 1):.5f}")
    probe.eval()
    return probe


def save_probe(probe: PoseProbe, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"state": probe.state_dict(), "num_patches": probe.num_patches, "dim": probe.dim,
                "per_patch": probe.per_patch}, path)


def load_probe(path: str, device) -> PoseProbe:
    ck = torch.load(path, map_location=device, weights_only=False)
    probe = PoseProbe(ck["num_patches"], ck["dim"], per_patch=ck["per_patch"]).to(device)
    probe.load_state_dict(ck["state"])
    probe.eval()
    return probe


@torch.no_grad()
def dynamics_errors(wm: WorldModel, probe: PoseProbe, dataset, device, batch_size: int = 32,
                    min_disp: float = 1.0, max_batches: Optional[int] = None) -> Dict[str, float]:
    """One-step object-pose prediction errors on contact transitions of ``dataset``."""
    wm.eval()
    H = wm.num_hist
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    pos_err, rot_err, disp_err = [], [], []
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        st = batch["states"].to(device)                                     # (B, L, 5)
        z = wm.encode_obs(batch["obs"].to(device))
        pred = wm.predict(z[:, :H], batch["actions"].to(device)[:, :H])     # predicts frames 1..H
        contact = batch["contacts"].to(device)[:, :H] > 0
        prev, true = st[:, :H], st[:, 1:H + 1]
        valid = contact & torch.isfinite(prev).all(-1) & torch.isfinite(true).all(-1)
        if not valid.any():
            continue
        xy, th = PoseProbe.decode(probe(pred[valid]))
        p, p0, t = true[valid][:, 2:4], prev[valid][:, 2:4], true[valid][:, 4]
        pos_err.append((torch.linalg.norm(xy - p, dim=-1) / WORKSPACE).cpu().numpy())
        rot_err.append(torch.rad2deg(torch.abs(torch.atan2(torch.sin(th - t), torch.cos(th - t)))).cpu().numpy())
        true_d = p - p0
        moved = torch.linalg.norm(true_d, dim=-1) >= min_disp
        if moved.any():
            disp_err.append((torch.linalg.norm((xy - p0)[moved] - true_d[moved], dim=-1)
                             / torch.linalg.norm(true_d[moved], dim=-1)).cpu().numpy())
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0)
    pe, re, de = cat(pos_err), cat(rot_err), cat(disp_err)
    return {
        "contact_position_error_pct": float(100 * pe.mean()) if len(pe) else float("nan"),
        "contact_rotation_error_deg": float(re.mean()) if len(re) else float("nan"),
        "normalized_displacement_error": float(de.mean()) if len(de) else float("nan"),
        "n_contact_transitions": int(len(pe)),
        "n_moving_transitions": int(len(de)),
    }
