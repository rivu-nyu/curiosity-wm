"""ToyPush: a tiny pure-numpy pushing environment with the PushT interface.

It exists so the full pipeline (exploration, collection, WM training, planning, analysis)
can be smoke-tested on CPU without pymunk / gym-pusht. Coordinates live in a 512 x 512
workspace like PushT; a round pusher pushes a round block towards a goal.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Tuple

import numpy as np

from .base import SnapshotEnv

WORKSPACE = 512.0


class ToyPushEnv(SnapshotEnv):
    action_type = "continuous"
    action_dim = 2

    def __init__(self, img_size: int = 64, max_episode_steps: int = 100, max_speed: float = 30.0,
                 agent_radius: float = 15.0, block_radius: float = 40.0, success_dist: float = 20.0, **_: Any):
        self.img_size = img_size
        self.max_episode_steps = max_episode_steps
        self.max_speed = max_speed
        self.ra, self.rb = agent_radius, block_radius
        self.success_dist = success_dist
        self.rng = np.random.default_rng(0)
        self.s: Dict[str, Any] = {}
        self._last_obs: np.ndarray | None = None
        self._last_info: Dict[str, Any] = {}

    # ------------------------------------------------------------------ physics
    def _info(self, n_contacts: int = 0) -> Dict[str, Any]:
        s = self.s
        d = float(np.linalg.norm(s["block"] - s["goal"]))
        return {
            "agent_pos": s["agent"].astype(np.float32).copy(),
            "block_pos": s["block"].astype(np.float32).copy(),
            "block_angle": float(s["angle"]),
            "n_contacts": int(n_contacts),
            "goal_dist": d,
            "is_success": d < self.success_dist,
        }

    def _render(self, agent, block, angle, goal) -> np.ndarray:
        n = self.img_size
        scale = n / WORKSPACE
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
        img = np.full((n, n, 3), 245, dtype=np.uint8)

        def disk(c, r):
            return (xx - c[0] * scale) ** 2 + (yy - c[1] * scale) ** 2 <= (r * scale) ** 2

        img[disk(goal, self.rb)] = (200, 235, 200)
        img[disk(block, self.rb)] = (110, 110, 140)
        # orientation marker so the block angle is visible
        tip = block + 0.6 * self.rb * np.array([np.cos(angle), np.sin(angle)])
        img[disk(tip, 0.25 * self.rb)] = (230, 80, 80)
        img[disk(agent, self.ra)] = (40, 110, 220)
        return img

    def _obs(self) -> np.ndarray:
        s = self.s
        return self._render(s["agent"], s["block"], s["angle"], s["goal"])

    # ------------------------------------------------------------------ API
    def reset(self, seed: int | None = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        r = self.rng
        self.s = {
            "agent": r.uniform(60, 452, 2),
            "block": r.uniform(150, 362, 2),
            "angle": float(r.uniform(-np.pi, np.pi)),
            "goal": np.array([256.0, 256.0]),
            "t": 0,
        }
        if np.linalg.norm(self.s["agent"] - self.s["block"]) < self.ra + self.rb:
            self.s["agent"] = np.array([60.0, 60.0])
        self._last_obs, self._last_info = self._obs(), self._info()
        return self._last_obs, self._last_info

    def step(self, action):
        s = self.s
        target = np.clip(np.asarray(action, dtype=np.float64), 0.0, WORKSPACE)
        delta = target - s["agent"]
        dist = np.linalg.norm(delta)
        if dist > self.max_speed:
            delta = delta / dist * self.max_speed
        s["agent"] = np.clip(s["agent"] + delta, 0.0, WORKSPACE)

        contacts = 0
        offset = s["block"] - s["agent"]
        d = np.linalg.norm(offset)
        overlap = self.ra + self.rb - d
        if overlap > 0 and d > 1e-6:
            contacts = 1 + int(overlap > 5.0)
            n = offset / d
            s["block"] = np.clip(s["block"] + n * overlap, self.rb, WORKSPACE - self.rb)
            # off-centre pushes rotate the block
            torque = float(np.cross(np.append(n, 0), np.append(delta / (np.linalg.norm(delta) + 1e-6), 0))[2])
            s["angle"] = float((s["angle"] + 0.3 * torque + np.pi) % (2 * np.pi) - np.pi)

        s["t"] += 1
        info = self._info(contacts)
        reward = float(max(0.0, 1.0 - info["goal_dist"] / 300.0))
        terminated = bool(info["is_success"])
        truncated = s["t"] >= self.max_episode_steps
        self._last_obs, self._last_info = self._obs(), info
        return self._last_obs, reward, terminated, truncated, info

    def snapshot(self):
        return {"s": copy.deepcopy(self.s), "obs": self._last_obs.copy(), "info": dict(self._last_info)}

    def restore(self, state) -> None:
        self.s = copy.deepcopy(state["s"])
        self._last_obs = state["obs"]
        self._last_info = state["info"]

    def set_state(self, state):
        state = np.asarray(state, dtype=np.float64)
        if not self.s:
            self.reset(seed=0)
        self.s.update(agent=state[0:2].copy(), block=state[2:4].copy(), angle=float(state[4]), t=0)
        self._last_obs, self._last_info = self._obs(), self._info()
        return self._last_obs, self._last_info

    def sample_action(self, rng: np.random.Generator):
        return rng.uniform(0.0, WORKSPACE, size=2).astype(np.float32)

    def sample_local_action(self, rng: np.random.Generator, radius: float = 60.0):
        return np.clip(self.s["agent"] + rng.uniform(-radius, radius, 2), 0.0, WORKSPACE).astype(np.float32)

    def encode_action(self, action) -> np.ndarray:
        return (np.asarray(action, dtype=np.float32) / (WORKSPACE / 2.0)) - 1.0

    def decode_action(self, vec: np.ndarray):
        return np.clip((np.asarray(vec, dtype=np.float32) + 1.0) * (WORKSPACE / 2.0), 0.0, WORKSPACE)

    def goal_frame(self) -> np.ndarray:
        s = self.s
        return self._render(s["agent"], s["goal"], 0.0, s["goal"])
