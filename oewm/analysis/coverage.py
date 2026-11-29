"""Contact coverage and contact diversity of a trajectory dataset (Finding 8).

Definitions
-----------
* **Contact coverage** - fraction of transitions with at least one pusher/object contact.
* **Contact diversity** - normalised entropy (0..1) of where and how contacts happen:
  the pusher position expressed in the *block frame* (rotation-invariant contact
  location), the block orientation, and the direction of the resulting block motion.
  A dataset that only ever pushes one face of the T has low diversity even if its
  coverage is high.
* **Object motion** - statistics of block displacement / rotation on contact transitions.
"""
from __future__ import annotations

import glob
import os
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Sequence

import numpy as np


@dataclass
class CoverageStats:
    n_files: int
    transitions: int
    contact_transitions: int
    contact_coverage: float
    location_entropy: float
    orientation_entropy: float
    motion_direction_entropy: float
    contact_diversity: float
    mean_block_displacement: float
    mean_block_rotation: float

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def _norm_entropy(samples: np.ndarray, bins) -> float:
    """Entropy of a histogram normalised by log(#bins) -> [0, 1]."""
    if len(samples) == 0:
        return 0.0
    hist, _ = np.histogramdd(samples, bins=bins)
    p = hist.ravel() / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(hist.size)) if hist.size > 1 else 0.0


def contact_features(states: np.ndarray, contacts: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-contact-transition features from states (T+1, 5) and contacts (T,)."""
    s0, s1 = states[:-1], states[1:]
    hit = (contacts > 0) & np.isfinite(s0).all(-1) & np.isfinite(s1).all(-1)
    s0, s1 = s0[hit], s1[hit]
    rel = s0[:, 0:2] - s0[:, 2:4]                       # pusher relative to block
    th = s0[:, 4]
    c, s = np.cos(-th), np.sin(-th)
    local = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], -1)
    disp = s1[:, 2:4] - s0[:, 2:4]
    rot = np.angle(np.exp(1j * (s1[:, 4] - s0[:, 4])))
    return {
        "local_xy": local,
        "orientation": np.angle(np.exp(1j * th)),
        "motion_dir": np.arctan2(disp[:, 1], disp[:, 0]),
        "displacement": np.linalg.norm(disp, axis=-1),
        "rotation": np.abs(rot),
    }


def coverage_from_arrays(trajs: Iterable[Dict[str, np.ndarray]], n_files: int = 0,
                         location_range: float = 120.0, n_loc_bins: int = 8, n_angle_bins: int = 12) -> CoverageStats:
    total, hits = 0, 0
    feats: Dict[str, List[np.ndarray]] = {}
    for tr in trajs:
        contacts = np.asarray(tr.get("contacts", np.zeros(0)))
        total += len(contacts)
        hits += int((contacts > 0).sum())
        states = tr.get("states")
        if states is not None and len(states) == len(contacts) + 1 and len(contacts):
            for k, v in contact_features(np.asarray(states, np.float64), contacts).items():
                feats.setdefault(k, []).append(v)
    f = {k: np.concatenate(v) for k, v in feats.items()} if feats else {}
    loc_bins = [np.linspace(-location_range, location_range, n_loc_bins + 1)] * 2
    ang_bins = [np.linspace(-np.pi, np.pi, n_angle_bins + 1)]
    loc_e = _norm_entropy(np.clip(f["local_xy"], -location_range + 1e-6, location_range - 1e-6), loc_bins) if f else 0.0
    ori_e = _norm_entropy(f["orientation"][:, None], ang_bins) if f else 0.0
    mov = f["motion_dir"][f["displacement"] > 1e-3][:, None] if f else np.zeros((0, 1))
    mov_e = _norm_entropy(mov, ang_bins)
    return CoverageStats(
        n_files=n_files,
        transitions=total,
        contact_transitions=hits,
        contact_coverage=hits / max(total, 1),
        location_entropy=loc_e,
        orientation_entropy=ori_e,
        motion_direction_entropy=mov_e,
        contact_diversity=float(np.mean([loc_e, ori_e, mov_e])),
        mean_block_displacement=float(f["displacement"].mean()) if f and len(f["displacement"]) else 0.0,
        mean_block_rotation=float(f["rotation"].mean()) if f and len(f["rotation"]) else 0.0,
    )


def iter_trajectory_files(data_dirs: Sequence[str] | str):
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]
    for f in sorted(f for d in data_dirs for f in glob.glob(os.path.join(d, "*.npz"))):
        with np.load(f, allow_pickle=False) as z:
            if "actions" not in z:
                continue
            yield {
                "contacts": z["contacts"] if "contacts" in z else np.zeros(len(z["actions"]), np.int16),
                "states": z["states"] if "states" in z else None,
            }


def dataset_coverage(data_dirs: Sequence[str] | str, **kw) -> CoverageStats:
    trajs = list(iter_trajectory_files(data_dirs))
    return coverage_from_arrays(trajs, n_files=len(trajs), **kw)
