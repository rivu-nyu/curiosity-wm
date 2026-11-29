"""Mixed policy / exploration batch for DreamerV3 (Section 2.3 of the report).

With 32 parallel environments:

==========  ===========  ==========================================================
indices     mode         behaviour
==========  ===========  ==========================================================
0  - 15     ``policy``   action sampled from the DreamerV3 actor (unchanged)
16 - 19     ``random``   uniform over the full discrete action space (0..17 on Atari)
20 - 23     ``middle``   greedy: max pixel change in the middle band (brick wall)
24 - 27     ``lower``    greedy: max pixel change in the lower band (paddle / ball)
28 - 31     ``upper``    greedy: max pixel change in the upper band (score)
==========  ===========  ==========================================================

so 50 % of the interaction batch follows the learned policy and 50 % is exploratory.
The greedy modes do a one-step lookahead with ALE ``cloneState`` / ``restoreState``.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# fractions of the 210-pixel-high Atari screen
REGIONS = {
    "upper": (0.00, 0.14),
    "middle": (0.14, 0.45),
    "lower": (0.75, 1.00),
}

DEFAULT_SPLIT = (("policy", 16), ("random", 4), ("middle", 4), ("lower", 4), ("upper", 4))


EXPLORE_MODES = ("random", "middle", "lower", "upper")


def assign_modes(num_envs: int = 32, split: Sequence[Tuple[str, int]] = DEFAULT_SPLIT,
                 explore_fraction: Optional[float] = None) -> List[str]:
    """Mode for each env index.

    By default ``split`` (16 policy / 4 random / 4 middle / 4 lower / 4 upper) is rescaled to
    ``num_envs``. With ``explore_fraction`` (Finding 7 sweep: 0, .25, .5, .75) that fraction of
    envs explores, divided as evenly as possible over random / middle / lower / upper.
    """
    if explore_fraction is not None:
        n_explore = int(round(explore_fraction * num_envs))
        base, extra = divmod(n_explore, len(EXPLORE_MODES))
        split = [("policy", num_envs - n_explore)] + [(m, base + (i < extra)) for i, m in enumerate(EXPLORE_MODES)]
        return [name for name, c in split for _ in range(c)]
    total = sum(n for _, n in split)
    raw = [n * num_envs / total for _, n in split]
    counts = [int(np.floor(x)) for x in raw]
    for i in np.argsort([-(x - np.floor(x)) for x in raw])[: num_envs - sum(counts)]:
        counts[i] += 1  # largest-remainder rounding keeps the total exact
    modes: List[str] = []
    for (name, _), c in zip(split, counts):
        modes += [name] * c
    return modes


def region_pixel_change(prev: np.ndarray, curr: np.ndarray, region: str) -> float:
    lo, hi = REGIONS[region]
    h = prev.shape[0]
    a, b = int(lo * h), max(int(hi * h), int(lo * h) + 1)
    return float(np.abs(curr[a:b].astype(np.float32) - prev[a:b].astype(np.float32)).mean())


class GreedyRegionExplorer:
    """One-step lookahead on an ALE interface: pick the action maximising region change.

    Args:
        ale: an ``ale_py.ALEInterface``.
        action_set: list mapping agent action index -> ALE action (e.g. the legal/minimal set).
        repeat: frames each action is repeated for (DreamerV3 Atari uses 4).
    """

    def __init__(self, ale, action_set: Sequence, region: str, repeat: int = 4, seed: int = 0):
        self.ale = ale
        self.action_set = list(action_set)
        self.region = region
        self.repeat = repeat
        self.rng = np.random.default_rng(seed)

    def _screen(self) -> np.ndarray:
        return self.ale.getScreenRGB()

    def __call__(self, prev_frame: Optional[np.ndarray] = None) -> int:
        prev = self._screen() if prev_frame is None else prev_frame
        state = self.ale.cloneState()
        scores = np.zeros(len(self.action_set))
        for i, a in enumerate(self.action_set):
            for _ in range(self.repeat):
                self.ale.act(a)
                if self.ale.game_over():
                    break
            scores[i] = region_pixel_change(prev, self._screen(), self.region)
            self.ale.restoreState(state)
        scores += 1e-6 * self.rng.random(len(scores))  # random tie-breaking
        return int(np.argmax(scores))


class MixedBatchActor:
    """Combine a batch of policy actions with exploratory overrides.

    Works with any list of Gymnasium ALE envs (``env.unwrapped.ale``); used by
    ``demo_mixed_batch.py`` and as reference logic for the DreamerV3 wrapper.
    """

    def __init__(self, envs: Sequence, modes: Optional[Sequence[str]] = None, repeat: int = 4, seed: int = 0):
        self.envs = list(envs)
        self.modes = list(modes) if modes is not None else assign_modes(len(self.envs))
        self.rng = np.random.default_rng(seed)
        self.explorers: List[Optional[Callable]] = []
        for i, (env, mode) in enumerate(zip(self.envs, self.modes)):
            if mode in REGIONS:
                ale = env.unwrapped.ale
                action_set = env.unwrapped._action_set
                self.explorers.append(GreedyRegionExplorer(ale, action_set, mode, repeat, seed + i))
            else:
                self.explorers.append(None)

    def __call__(self, policy_actions: np.ndarray) -> np.ndarray:
        actions = np.array(policy_actions, copy=True)
        for i, mode in enumerate(self.modes):
            if mode == "random":
                actions[i] = self.rng.integers(self.envs[i].action_space.n)
            elif mode in REGIONS:
                actions[i] = self.explorers[i]()
        return actions

    def policy_mask(self) -> np.ndarray:
        """True for envs that follow the learned policy (useful to mask imagination starts)."""
        return np.array([m == "policy" for m in self.modes])
