"""Driver-side action override for the official DreamerV3 code (github.com/danijar/dreamerv3).

The override must happen in the *driver*, right after the actor produced the batch of
actions and *before* the transition is written to the replay buffer. That way the world
model is trained on the actions that were actually executed (overriding inside an env
wrapper would silently store the actor's action instead).

Usage inside ``embodied/core/driver.py`` (see dreamerv3_explore/README.md):

    from dreamerv3_explore import DriverActionOverride
    self._override = DriverActionOverride(self.envs, num_envs=len(self.envs))
    ...
    acts, outs, self.carry = self.policy(self.carry, obs, **self.kwargs)
    acts = self._override(acts, obs)          # <-- added line
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from .masking import explore_fraction_from_env, regions_from_env
from .mixed_batch import REGIONS, GreedyRegionExplorer, assign_modes


def find_ale(env):
    """Walk wrapper chains (``.env`` / ``._env``) to find an object exposing an ALE handle.

    Returns ``(ale, action_set, repeat)`` or ``(None, None, 4)`` if not found (e.g. envs
    running in subprocesses).
    """
    seen, node = set(), env
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        ale = getattr(node, "ale", None) or getattr(node, "_ale", None)
        if ale is not None and hasattr(ale, "cloneState"):
            actions = (getattr(node, "actionset", None) or getattr(node, "_actionset", None)
                       or getattr(node, "actions", None))
            repeat = getattr(node, "repeat", None) or getattr(node, "_repeat", None) or 4
            return ale, actions, int(repeat)
        node = getattr(node, "env", None) or getattr(node, "_env", None)
    return None, None, 4


class DriverActionOverride:
    """Replace ``acts['action'][i]`` for exploration envs according to :func:`assign_modes`."""

    def __init__(self, envs: Optional[Sequence] = None, num_envs: Optional[int] = None,
                 num_actions: Optional[int] = None, action_key: str = "action", seed: int = 0,
                 modes: Optional[Sequence[str]] = None, explore_fraction: Optional[float] = None,
                 regions: Optional[str] = None):
        n = num_envs if num_envs is not None else len(envs)
        if num_actions is None:  # 18 for actions=all, 4 for Breakout's minimal set (run_breakout.sh exports it)
            num_actions = int(os.environ.get("CURIOSITYWM_NUM_ACTIONS", 18))
        if explore_fraction is None:
            explore_fraction = explore_fraction_from_env()  # CURIOSITYWM_EXPLORE_FRACTION
        self.modes: List[str] = (list(modes) if modes is not None
                                 else assign_modes(n, explore_fraction=explore_fraction,
                                                   regions=regions or regions_from_env()))
        self.num_actions = num_actions
        self.action_key = action_key
        self.rng = np.random.default_rng(seed)
        self.explorers: Dict[int, GreedyRegionExplorer] = {}
        for i, mode in enumerate(self.modes):
            if mode not in REGIONS:
                continue
            ale, actions, repeat = find_ale(envs[i]) if envs is not None else (None, None, 4)
            if ale is None:
                print(f"[DriverActionOverride] env {i}: no in-process ALE handle, mode '{mode}' -> random")
                self.modes[i] = "random"
                continue
            actions = list(actions) if actions is not None else list(ale.getLegalActionSet())
            self.explorers[i] = GreedyRegionExplorer(ale, actions, mode, repeat=repeat, seed=seed + i)

    def policy_mask(self) -> np.ndarray:
        """True where the env follows the learned policy (e.g. to mask imagination starts)."""
        return np.array([m == "policy" for m in self.modes])

    def __call__(self, acts: Dict[str, np.ndarray], obs: Optional[Dict[str, np.ndarray]] = None):
        a = np.array(acts[self.action_key], copy=True)
        one_hot = a.ndim == 2 and a.shape[-1] == self.num_actions and a.dtype != np.int64
        is_first = None if obs is None else obs.get("is_first")
        for i, mode in enumerate(self.modes):
            if mode == "policy" or (is_first is not None and bool(is_first[i])):
                continue
            idx = int(self.rng.integers(self.num_actions)) if mode == "random" else self.explorers[i]()
            if one_hot:
                a[i] = 0
                a[i, idx] = 1
            else:
                a[i] = idx
        acts = dict(acts)
        acts[self.action_key] = a
        return acts
