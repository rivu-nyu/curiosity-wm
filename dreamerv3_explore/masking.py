"""Selective imagination start-state sampling (Findings 7 and 8).

DreamerV3 trains its actor and critic on imagined trajectories that start from posterior
latent states of replayed sequences; the actions inside imagination are sampled from the
current actor. CuriosityWM keeps **all** collected experience for world-model learning and
changes only *which replayed states are used to start imagination*:

``none``  unrestricted sampling: every replayed state is a start state (vanilla DreamerV3).
``soft``  soft weighting toward policy-collected states: starts from exploratory envs get
          relative weight ``alpha`` (0 < alpha < 1, ``CURIOSITYWM_SOFT_ALPHA``).
``hard``  hard masking: starts from exploratory envs are excluded.

Two equivalent integrations are provided:

* :func:`start_state_weights` - per-start weights applied to the actor and critic losses
  (cheap; works inside a jitted loss). Weights are renormalised to mean 1.
* :func:`sample_start_indices` - explicit resampling of start-state indices with the same
  probabilities (use when the imagination batch is built by indexing).

The world-model loss is never weighted. Functions take an array module ``xp``
(``numpy`` or ``jax.numpy``).
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from .mixed_batch import assign_modes

MASK_MODES = ("none", "soft", "hard")
_ALIASES = {"actor": "hard", "actor_critic": "hard", "mask": "hard", "weight": "soft"}
FLAG_KEY = "is_explore"


def mask_mode_from_env(default: str = "none") -> str:
    mode = os.environ.get("CURIOSITYWM_MASK", default)
    mode = _ALIASES.get(mode, mode)
    if mode not in MASK_MODES:
        raise ValueError(f"CURIOSITYWM_MASK must be one of {MASK_MODES}, got {mode!r}")
    return mode


def soft_alpha_from_env(default: float = 0.25) -> float:
    a = float(os.environ.get("CURIOSITYWM_SOFT_ALPHA", default))
    if not 0.0 < a < 1.0:
        raise ValueError("CURIOSITYWM_SOFT_ALPHA must be in (0, 1)")
    return a


def mask_target_from_env(default: str = "actor_critic") -> str:
    t = os.environ.get("CURIOSITYWM_MASK_TARGET", default)
    if t not in ("actor", "actor_critic"):
        raise ValueError("CURIOSITYWM_MASK_TARGET must be 'actor' or 'actor_critic'")
    return t


def explore_fraction_from_env() -> Optional[float]:
    v = os.environ.get("CURIOSITYWM_EXPLORE_FRACTION")
    return None if v in (None, "") else float(v)


def regions_from_env(default: str = "nohud") -> str:
    return os.environ.get("CURIOSITYWM_REGIONS", default)


def explore_flags(num_envs: int, explore_fraction: Optional[float] = None, regions: Optional[str] = None) -> np.ndarray:
    """Boolean per env index: True if the env is driven by an exploration mode."""
    modes = assign_modes(num_envs, explore_fraction=explore_fraction, regions=regions or regions_from_env())
    return np.array([m != "policy" for m in modes])


def start_probabilities(is_explore, mode: str = "hard", alpha: float = 0.25, xp=np):
    """Unnormalised start-state weights: 1 for policy states, alpha / 0 / 1 for exploratory."""
    mode = _ALIASES.get(mode, mode)
    if mode not in MASK_MODES:
        raise ValueError(f"unknown mask mode {mode!r}")
    explore = is_explore.astype(xp.float32)
    if mode == "none":
        return xp.ones_like(explore)
    w_explore = alpha if mode == "soft" else 0.0
    return (1.0 - explore) + w_explore * explore


def start_state_weights(is_explore, mode: str = "hard", alpha: float = 0.25, target: str = "actor_critic",
                        xp=np) -> Dict[str, object]:
    """Per-start loss weights (mean 1) for the actor and critic imagination losses."""
    p = start_probabilities(is_explore, mode, alpha, xp)
    w = p / xp.maximum(p.mean(), 1e-6)
    ones = xp.ones_like(w)
    return {"actor": w, "critic": w if target == "actor_critic" else ones}


def sample_start_indices(is_explore: np.ndarray, n: int, mode: str = "hard", alpha: float = 0.25,
                         rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Sample ``n`` start-state indices (into the flattened replay positions) with replacement."""
    rng = rng or np.random.default_rng()
    p = np.asarray(start_probabilities(np.asarray(is_explore).reshape(-1), mode, alpha), dtype=np.float64)
    if p.sum() <= 0:  # every start is exploratory: fall back to uniform rather than crash
        p = np.ones_like(p)
    return rng.choice(len(p), size=n, replace=True, p=p / p.sum())


# backwards-compatible name used in earlier versions of this module
def imagination_weights(is_explore, mode: str = "hard", xp=np, alpha: float = 0.25, target: str = "actor_critic"):
    return start_state_weights(is_explore, mode, alpha, target, xp)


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


def wrap_env_for_index(env, index: int, num_envs: int, explore_fraction: Optional[float] = None,
                       regions: Optional[str] = None):
    """Call from DreamerV3's ``make_env``: tags env ``index`` with its exploration flag."""
    if explore_fraction is None:
        explore_fraction = explore_fraction_from_env()
    return ExploreFlagEnv(env, bool(explore_flags(num_envs, explore_fraction, regions)[index % num_envs]))
