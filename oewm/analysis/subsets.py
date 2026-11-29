"""Controlled offline subsets that vary size and contact coverage independently (Finding 8, analysis 3).

Trajectories are cut into fixed-length *segments*. Each segment is labelled contact-rich or
contact-free; segments are then sampled to hit a target number of transitions and a target
contact coverage, giving e.g. equal-size / different-coverage and equal-coverage /
different-size datasets. Segment length must be at least the WM window span
((num_hist + num_pred) * frameskip) so every segment yields training windows.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Sequence

import numpy as np


def load_segments(data_dirs: Sequence[str], seg_len: int) -> List[Dict[str, np.ndarray]]:
    segs = []
    files = sorted(f for d in data_dirs for f in glob.glob(os.path.join(d, "*.npz")))
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            if "actions" not in z:
                continue
            T = len(z["actions"])
            contacts = z["contacts"] if "contacts" in z else np.zeros(T, np.int16)
            states = z["states"] if "states" in z else np.full((T + 1, 5), np.nan, np.float32)
            for s in range(0, T - seg_len + 1, seg_len):
                segs.append({
                    "obs": z["obs"][s:s + seg_len + 1],
                    "actions": z["actions"][s:s + seg_len],
                    "rewards": z["rewards"][s:s + seg_len],
                    "contacts": contacts[s:s + seg_len],
                    "states": states[s:s + seg_len + 1],
                    "kind": np.asarray(str(z["kind"]) if "kind" in z else "optimal"),
                    "source": np.asarray(os.path.basename(f)),
                })
    return segs


def build_subset(segments: List[Dict[str, np.ndarray]], n_transitions: int, target_coverage: float,
                 seed: int = 0) -> List[Dict[str, np.ndarray]]:
    """Greedily add segments so that transitions -> n_transitions and coverage -> target."""
    rng = np.random.default_rng(seed)
    frac = np.array([float((s["contacts"] > 0).mean()) for s in segments])
    order = rng.permutation(len(segments))
    chosen, used = [], np.zeros(len(segments), bool)
    tot, hits = 0, 0.0
    seg_len = len(segments[0]["actions"]) if segments else 1
    while tot + seg_len <= n_transitions and not used.all():
        cur = hits / tot if tot else 0.0
        want_more = cur < target_coverage
        cand = [i for i in order if not used[i]]
        # pick the unused segment that moves coverage the right way the most (random tie-break)
        scores = np.array([frac[i] if want_more else -frac[i] for i in cand])
        best = cand[int(np.argmax(scores + 1e-6 * rng.random(len(cand))))]
        used[best] = True
        chosen.append(segments[best])
        tot += seg_len
        hits += frac[best] * seg_len
    return chosen


def write_subset(chosen: List[Dict[str, np.ndarray]], out_dir: str, meta: dict) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    for i, s in enumerate(chosen):
        # one "episode" per segment so the train/val split works on segments
        np.savez_compressed(os.path.join(out_dir, f"seg{i:05d}_opt.npz"),
                            **{k: v for k, v in s.items() if k != "source"})
    tot = sum(len(s["actions"]) for s in chosen)
    hits = sum(int((s["contacts"] > 0).sum()) for s in chosen)
    info = {**meta, "segments": len(chosen), "transitions": tot, "contact_coverage": hits / max(tot, 1)}
    with open(os.path.join(out_dir, "subset.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info
