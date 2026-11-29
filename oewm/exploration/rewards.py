"""Reward functions used by the action scorer.

* **Optimal (extrinsic / task) scores** pick the reward-maximising action.
* **Exploration (intrinsic / curiosity) scores** pick the best *exploratory* action,
  e.g. maximise pusher/T-block collisions in PushT or pixel-to-pixel change in a
  region of the Atari screen (score bar, brick wall, paddle area).

All functions share the signature ``fn(prev_obs, obs, reward, info) -> float``.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np

RewardFn = Callable[[np.ndarray, np.ndarray, float, dict], float]

# Vertical bands (fractions of frame height) for the Breakout screen (210 x 160).
ATARI_REGIONS: Dict[str, Tuple[float, float]] = {
    "upper": (0.00, 0.14),   # score / lives bar  -> "score change"
    "middle": (0.14, 0.45),  # brick wall         -> "breakout tile"
    "lower": (0.75, 1.00),   # paddle + ball near paddle -> "disk movement change"
    "full": (0.00, 1.00),
}


def pixel_change(prev: np.ndarray, curr: np.ndarray, region: Optional[Tuple[float, float]] = None) -> float:
    """Mean absolute per-pixel change in [0, 1], optionally restricted to a vertical band."""
    if region is not None:
        h = prev.shape[0]
        lo, hi = int(region[0] * h), max(int(region[1] * h), int(region[0] * h) + 1)
        prev, curr = prev[lo:hi], curr[lo:hi]
    return float(np.abs(curr.astype(np.float32) - prev.astype(np.float32)).mean() / 255.0)


# ----------------------------------------------------------------------------- intrinsic
def make_pixel_change(region: str = "full") -> RewardFn:
    band = ATARI_REGIONS[region]

    def fn(prev, obs, reward, info):
        return pixel_change(prev, obs, band)

    fn.__name__ = f"pixel_change_{region}"
    return fn


def collisions(prev, obs, reward, info) -> float:
    """PushT: number of contact points between the pusher and the T block."""
    return float(info.get("n_contacts", 0))


def collisions_plus_motion(prev, obs, reward, info) -> float:
    """PushT: collisions, with whole-frame pixel change as a tie-breaker."""
    return collisions(prev, obs, reward, info) + 10.0 * pixel_change(prev, obs)


# ----------------------------------------------------------------------------- extrinsic
def pusht_optimal(prev, obs, reward, info, dist_weight: float = 1.0) -> float:
    """Greedy task score: coverage reward minus normalised pusher->block distance."""
    agent = np.asarray(info.get("agent_pos", (0.0, 0.0)), dtype=np.float32)
    block = np.asarray(info.get("block_pos", agent), dtype=np.float32)
    dist = float(np.linalg.norm(agent - block)) / 512.0
    return float(reward) - dist_weight * dist


def _breakout_alignment(frame: np.ndarray) -> float:
    """Heuristic: negative |x_ball - x_paddle| in [−1, 0]; 0 if ball/paddle not found."""
    h = frame.shape[0]
    red = (frame[..., 0] > 150) & (frame[..., 1] < 100) & (frame[..., 2] < 100)
    ball_rows = red[int(0.45 * h): int(0.90 * h)]
    paddle_rows = red[int(0.90 * h): int(0.93 * h) + 2]
    by, bx = np.nonzero(ball_rows)
    py, px = np.nonzero(paddle_rows)
    if len(bx) == 0 or len(px) == 0:
        return 0.0
    return -abs(float(bx.mean()) - float(px.mean())) / frame.shape[1]


def atari_optimal(prev, obs, reward, info, align_weight: float = 0.05) -> float:
    """Greedy task score: game reward + small paddle/ball alignment shaping − life loss."""
    penalty = 1.0 if info.get("life_lost", False) else 0.0
    return float(reward) + align_weight * _breakout_alignment(obs) - penalty


def no_intrinsic(prev, obs, reward, info) -> float:
    """Ablation: no intrinsic signal -> the exploratory action is a random non-optimal one."""
    return 0.0


# ----------------------------------------------------------------------------- registry
def get_reward_fn(name: str, **kwargs) -> RewardFn:
    """Look up a reward function. Stateful rewards (``rnd``) accept constructor kwargs."""
    if name == "rnd":
        from .rnd import RNDReward

        return RNDReward(**kwargs)
    if name.startswith("pixel_change"):
        region = name.split("pixel_change_", 1)[1] if "_" in name[len("pixel_change"):] else "full"
        return make_pixel_change(region)
    table: Dict[str, RewardFn] = {
        "collisions": collisions,
        "collisions_plus_motion": collisions_plus_motion,
        "pusht_optimal": pusht_optimal,
        "atari_optimal": atari_optimal,
        "extrinsic": lambda prev, obs, r, info: float(r),
        "none": no_intrinsic,
    }
    if name not in table:
        raise KeyError(f"Unknown reward fn {name!r}. Options: rnd, pixel_change[_region], {list(table)}")
    return table[name]
