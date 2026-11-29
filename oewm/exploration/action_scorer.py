"""Action scorer (Figure 2 in the report).

From the current state, the scorer evaluates ``n`` candidate actions by simulating each
one (snapshot -> step -> restore) and scores the outcome with

* an **optimal** (task) reward  -> the optimal action, and
* an **exploration** reward     -> the best exploratory action *other than* the optimal one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from ..envs.base import SnapshotEnv
from .rewards import RewardFn


@dataclass
class ScoredActions:
    actions: List
    optimal_scores: np.ndarray
    explore_scores: np.ndarray
    optimal_idx: int
    explore_idx: int

    @property
    def optimal(self):
        return self.actions[self.optimal_idx]

    @property
    def exploratory(self):
        return self.actions[self.explore_idx]


class ActionScorer:
    def __init__(
        self,
        env: SnapshotEnv,
        optimal_fn: RewardFn,
        explore_fn: RewardFn,
        n_candidates: int = 16,
        action_repeat: int = 1,
        local_radius: float = 60.0,
        local_fraction: float = 0.75,
        seed: int = 0,
    ):
        self.env = env
        self.optimal_fn = optimal_fn
        self.explore_fn = explore_fn
        self.n_candidates = n_candidates
        self.action_repeat = action_repeat
        self.local_radius = local_radius
        self.local_fraction = local_fraction
        self.rng = np.random.default_rng(seed)
        #: optional ScoreLog; every scoring call is recorded to train the neural scorer
        self.log = None

    # ------------------------------------------------------------------ candidates
    def candidates(self) -> List:
        env = self.env
        if env.action_type == "discrete":
            n = env.num_actions
            if self.n_candidates >= n:
                return list(range(n))
            return list(self.rng.choice(n, size=self.n_candidates, replace=False))
        n_local = int(self.n_candidates * self.local_fraction)
        acts = []
        local = getattr(env, "sample_local_action", None)
        for i in range(self.n_candidates):
            if local is not None and i < n_local:
                acts.append(local(self.rng, self.local_radius))
            else:
                acts.append(env.sample_action(self.rng))
        return acts

    # ------------------------------------------------------------------ scoring
    def simulate(self, action):
        """Apply ``action`` for ``action_repeat`` steps from the current state (no restore)."""
        prev = self.env.last_obs
        total_r, obs, info, done = 0.0, prev, {}, False
        for _ in range(self.action_repeat):
            obs, r, term, trunc, info = self.env.step(action)
            total_r += r
            if term or trunc:
                done = True
                break
        return prev, obs, total_r, info, done

    def score(self, actions: Sequence) -> ScoredActions:
        root = self.env.snapshot()
        opt = np.zeros(len(actions), dtype=np.float64)
        exp = np.zeros(len(actions), dtype=np.float64)
        for i, a in enumerate(actions):
            prev, obs, r, info, _ = self.simulate(a)
            opt[i] = self.optimal_fn(prev, obs, r, info)
            exp[i] = self.explore_fn(prev, obs, r, info)
            self.env.restore(root)
        # random tie-breaking
        opt_j = opt + 1e-6 * self.rng.random(len(actions))
        exp_j = exp + 1e-6 * self.rng.random(len(actions))
        if self.log is not None:
            self.log.add(self.env.last_obs, np.stack([self.env.encode_action(a) for a in actions]), opt, exp)
        oi = int(np.argmax(opt_j))
        exp_j[oi] = -np.inf  # exploratory action must differ from the optimal one
        ei = int(np.argmax(exp_j)) if len(actions) > 1 else oi
        return ScoredActions(list(actions), opt, exp, oi, ei)

    def select(self) -> ScoredActions:
        return self.score(self.candidates())
