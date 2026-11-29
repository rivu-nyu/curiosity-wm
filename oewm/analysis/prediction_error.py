"""Contact-dependent latent prediction error (Finding 8, analysis 2).

For every training window the world model predicts the next latent at each history
position. Each prediction is labelled *contact* if the transition it predicts contained at
least one pusher/object contact, otherwise *free motion*. We report the mean latent MSE of
each group and their ratio (contact / free). Hypothesis: ~3.0 for a WM trained on random
data, decreasing toward ~1.5 with collision-based exploration.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..models.world_model import WorldModel


@torch.no_grad()
def contact_prediction_error(wm: WorldModel, dataset, device, batch_size: int = 32,
                             max_batches: int | None = None) -> Dict[str, float]:
    wm.eval()
    H = wm.num_hist
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    errs = {True: [], False: []}
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        obs = batch["obs"].to(device)
        acts = batch["actions"].to(device)
        z = wm.encode_obs(obs)
        pred = wm.predict(z[:, :H], acts[:, :H])
        mse = ((pred - z[:, 1:H + 1]) ** 2).mean(dim=(-1, -2)).cpu().numpy()     # (B, H)
        contact = (batch["contacts"][:, :H] > 0).numpy()                          # (B, H)
        errs[True].append(mse[contact])
        errs[False].append(mse[~contact])
    c = np.concatenate(errs[True]) if errs[True] else np.zeros(0)
    f = np.concatenate(errs[False]) if errs[False] else np.zeros(0)
    mc = float(c.mean()) if len(c) else float("nan")
    mf = float(f.mean()) if len(f) else float("nan")
    return {
        "contact_error": mc,
        "free_error": mf,
        "contact_to_free_ratio": mc / mf if len(c) and len(f) and mf > 0 else float("nan"),
        "n_contact": int(len(c)),
        "n_free": int(len(f)),
    }
