"""Selective imagination masking (Finding 6).

Exploratory trajectories stay in the replay buffer and are used for **world-model**
learning unchanged. What changes is the **actor-critic** update: DreamerV3 starts one
imagined rollout from every replayed latent state; starts that come from exploratory
environments are down-weighted (or removed) in the selected losses.

Modes
-----
``none``          no masking (plain mixed exploration).
``actor``         exploratory starts do not contribute to the actor loss (default).
``actor_critic``  exploratory starts contribute to neither actor nor critic loss.

Weights are renormalised so the mean weight over the batch stays 1, which keeps the
effective learning rate comparable across exploration fractions.

The functions take an array module ``xp`` (``numpy`` or ``jax.numpy``) so the same code is
used inside DreamerV3's jitted loss and in plain-numpy tests.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from .mixed_batch import assign_modes

MASK_MODES = ("none", "actor", "actor_critic")
FLAG_KEY = "is_explore"


def mask_mode_from_env(default: str = "none") -> str:
    mode = os.environ.get("CURIOSITYWM_MASK", default)
    if mode not in MASK_MODES:
        raise ValueError(f"CURIOSITYWM_MASK must be one of {MASK_MODES}, got {mode!r}")
    return mode


def explore_fraction_from_env() -> Optional[float]:
    v = os.environ.get("CURIOSITYWM_EXPLORE_FRACTION")
    return None if v in (None, "") else float(v)


def explore_flags(num_envs: int, explore_fraction: Optional[float] = None) -> np.ndarray:
    """Boolean per env index: True if the env is driven by an exploration mode."""
    return np.array([m != "policy" for m in assign_modes(num_envs, explore_fraction=explore_fraction)])


def imagination_weights(is_explore, mode: str = "actor", xp=np) -> Dict[str, object]:
    """Per-start loss weights for imagined rollouts.

    is_explore: array of any shape (e.g. (B, T) replay positions flattened to imagination
    starts), truthy where the start state came from an exploratory env.
    Returns {"actor": w_actor, "critic": w_critic}, same shape, mean 1 over kept starts.
    """
    if mode not in MASK_MODES:
        raise ValueError(f"unknown mask mode {mode!r}")
    ones = xp.ones_like(is_explore, dtype=xp.float32)
    if mode == "none":
        return {"actor": ones, "critic": ones}
    keep = 1.0 - is_explore.astype(xp.float32)
    w = keep / xp.maximum(keep.mean(), 1e-6)
    return {"actor": w, "critic": w if mode == "actor_critic" else ones}


def weighted_mean(loss, weights, xp=np):
    """Mean of a per-start loss (..., H) or (...) under per-start weights (...)."""
    while weights.ndim < loss.ndim:
        weights = weights[..., None]
    return (loss * weights).mean()


class ExploreFlagEnv:
    """DreamerV3 ``embodied.Env`` wrapper adding a constant ``is_explore`` observation.

    The flag rides along into the replay buffer, so the agent's loss can read
    ``data['is_explore']`` for every replayed step. Exclude it from the encoder/decoder
    inputs in the DreamerV3 config (see dreamerv3_explore/README.md).
    """

    def __init__(self, env, is_explore: bool):
        self.env = env
        self.flag = bool(is_explore)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.env, name)

    @property
    def obs_space(self):
        try:
            from elements import Space  # DreamerV3 (2024+)
        except ImportError:  # older DreamerV3 releases
            from embodied import Space

        spaces = dict(self.env.obs_space)
        spaces[FLAG_KEY] = Space(bool)
        return spaces

    @property
    def act_space(self):
        return self.env.act_space

    def step(self, action):
        obs = self.env.step(action)
        obs = dict(obs)
        obs[FLAG_KEY] = np.asarray(self.flag)
        return obs

    def close(self):
        return self.env.close()


def wrap_env_for_index(env, index: int, num_envs: int, explore_fraction: Optional[float] = None):
    """Call from DreamerV3's ``make_env``: tags env ``index`` with its exploration flag."""
    if explore_fraction is None:
        explore_fraction = explore_fraction_from_env()
    return ExploreFlagEnv(env, bool(explore_flags(num_envs, explore_fraction)[index % num_envs]))
