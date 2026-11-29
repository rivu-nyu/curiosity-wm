"""Tree-based local search around the optimal path (Figure 3 in the report).

Given the current greedy plan over a local window, we branch off at several points with
alternative actions, roll each branch out to the end of the window and score it with the
optimal reward. If a branch beats the current plan, it becomes the new optimal path
(the light-blue line in Fig. 3). Every explored branch is kept as a *suboptimal* trajectory
for world-model training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from .action_scorer import ActionScorer


def state_vector(info: dict) -> np.ndarray:
    """[agent_x, agent_y, block_x, block_y, block_angle] (NaN where unavailable, e.g. Atari)."""
    agent = info.get("agent_pos")
    block = info.get("block_pos")
    if agent is None or block is None:
        return np.full(5, np.nan, dtype=np.float32)
    return np.array([*np.asarray(agent)[:2], *np.asarray(block)[:2], info.get("block_angle", 0.0)], dtype=np.float32)


@dataclass
class Trajectory:
    """A contiguous trajectory: ``obs[0..T]``, ``actions[0..T-1]``.

    ``contacts[t]`` is the number of pusher/object contact points after action ``t``;
    ``states[t]`` is the low-dimensional state of frame ``t`` (used only for analysis).
    """

    obs: List[np.ndarray] = field(default_factory=list)
    actions: List = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    kind: str = "optimal"
    contacts: List[int] = field(default_factory=list)
    states: List[np.ndarray] = field(default_factory=list)

    @classmethod
    def start(cls, obs: np.ndarray, info: dict | None, kind: str) -> "Trajectory":
        return cls(obs=[obs], kind=kind, states=[state_vector(info or {})])

    def __len__(self) -> int:
        return len(self.actions)

    def add(self, action, obs, reward, info: dict | None = None) -> None:
        info = info or {}
        self.actions.append(action)
        self.obs.append(obs)
        self.rewards.append(float(reward))
        self.contacts.append(int(info.get("n_contacts", 0)))
        self.states.append(state_vector(info))


class LocalTreeSearch:
    def __init__(self, scorer: ActionScorer, window: int = 8, n_branches: int = 4, seed: int = 0):
        self.scorer = scorer
        self.env = scorer.env
        self.window = window
        self.n_branches = n_branches
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ rollouts
    def _rollout(self, plan: List) -> Tuple[float, Trajectory, bool]:
        """Execute ``plan`` from the current state, return (optimal return, traj, done)."""
        traj = Trajectory.start(self.env.last_obs, self.env.last_info, "suboptimal")
        ret = 0.0
        for a in plan:
            prev, obs, r, info, done = self.scorer.simulate(a)
            ret += self.scorer.optimal_fn(prev, obs, r, info)
            traj.add(a, obs, r, info)
            if done:
                return ret, traj, True
        return ret, traj, False

    def greedy_plan(self, length: int) -> List:
        """Build a greedy plan by repeatedly taking the scorer's optimal action."""
        root = self.env.snapshot()
        plan = []
        for _ in range(length):
            sel = self.scorer.select()
            plan.append(sel.optimal)
            *_, done = self.scorer.simulate(sel.optimal)
            if done:
                break
        self.env.restore(root)
        return plan

    # ------------------------------------------------------------------ search
    def search(self, plan: List | None = None) -> Tuple[List, List[Trajectory]]:
        """Return (best plan in the local window, list of explored suboptimal branches)."""
        root = self.env.snapshot()
        if plan is None:
            plan = self.greedy_plan(self.window)
        if not plan:
            return plan, []
        best_ret, _, _ = self._rollout(plan)
        self.env.restore(root)
        best_plan = list(plan)
        branches: List[Trajectory] = []

        for _ in range(self.n_branches):
            t = int(self.rng.integers(len(best_plan)))  # branch point on the current best path
            # replay prefix, then branch with exploratory actions for the rest of the window
            prefix = best_plan[:t]
            ret_prefix, _, done = self._rollout(prefix)
            new_plan = list(prefix)
            if not done:
                for k in range(t, len(best_plan)):
                    sel = self.scorer.select()
                    a = sel.exploratory if k == t else (sel.optimal if self.rng.random() < 0.5 else sel.exploratory)
                    new_plan.append(a)
                    *_, d = self.scorer.simulate(a)
                    if d:
                        break
            self.env.restore(root)
            ret, traj, _ = self._rollout(new_plan)
            self.env.restore(root)
            branches.append(traj)
            if ret > best_ret:
                best_ret, best_plan = ret, new_plan
        return best_plan, branches
