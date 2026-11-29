"""Mixed policy / exploration batch for DreamerV3 (Findings 6, 8 and 9).

With 32 parallel environments (primary ``nohud`` preset):

==========  ===========  ==========================================================
indices     mode         behaviour
==========  ===========  ==========================================================
0  - 15     ``policy``   action sampled from the DreamerV3 actor (unchanged)
16 - 19     ``random``   uniform over the full discrete action space (0..17 on Atari)
20 - 25     ``middle``   greedy: max pixel change in the brick-wall band
26 - 31     ``lower``    greedy: max pixel change in the paddle / ball band
==========  ===========  ==========================================================

Other presets: ``hud`` (4 middle, 4 lower, 4 ``upper`` = score/HUD band) and ``whole``
(12 whole-frame explorers). 50 % of the batch follows the learned policy. The greedy modes
do a one-step lookahead with ALE ``cloneState`` / ``restoreState``.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# fractions of the 210-pixel-high Atari screen
REGIONS = {
    "upper": (0.00, 0.14),   # HUD: score and lives (reward-correlated)
    "middle": (0.14, 0.45),  # brick wall
    "lower": (0.75, 1.00),   # paddle and ball near the paddle
    "full": (0.00, 1.00),    # whole frame (generic visual novelty)
}

# Region presets for the 12 pixel-change explorers (Findings 6 and 9):
#   nohud   gameplay regions only, HUD excluded (primary configuration)
#   hud     gameplay regions + HUD/score region
#   whole   whole-frame pixel change
REGION_PRESETS = {
    "nohud": ("middle", "lower"),
    "hud": ("middle", "lower", "upper"),
    "whole": ("full",),
}
DEFAULT_REGIONS = "nohud"
N_RANDOM, N_REGION = 4, 12   # per 32 envs, alongside 16 policy envs


def _counts(total: int, names: Sequence[str]) -> List[Tuple[str, int]]:
    base, extra = divmod(total, len(names))
    return [(m, base + (i < extra)) for i, m in enumerate(names)]


def default_split(regions: str = DEFAULT_REGIONS) -> List[Tuple[str, int]]:
    return [("policy", 16), ("random", N_RANDOM)] + _counts(N_REGION, REGION_PRESETS[regions])


DEFAULT_SPLIT = tuple(default_split(DEFAULT_REGIONS))


def assign_modes(num_envs: int = 32, split: Optional[Sequence[Tuple[str, int]]] = None,
                 explore_fraction: Optional[float] = None, regions: str = DEFAULT_REGIONS) -> List[str]:
    """Mode for each env index.

    Default (32 envs): 16 policy, 4 random, 12 region pixel-change explorers split over the
    regions of the ``regions`` preset (``nohud`` -> 6 middle + 6 lower). Rescaled for other
    ``num_envs``. With ``explore_fraction`` (Finding 8 sweep: 0, .25, .5, .75) that fraction of
    envs explores, keeping the 1 : 3 ratio of random to region explorers.
    """
    if explore_fraction is not None:
        n_explore = int(round(explore_fraction * num_envs))
        n_random = int(round(n_explore * N_RANDOM / (N_RANDOM + N_REGION)))
        split = [("policy", num_envs - n_explore), ("random", n_random)] + _counts(n_explore - n_random,
                                                                                   REGION_PRESETS[regions])
        return [name for name, c in split for _ in range(c)]
    split = list(split) if split is not None else default_split(regions)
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
