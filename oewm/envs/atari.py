"""Atari (ALE) wrapper with ``cloneState`` / ``restoreState`` snapshotting."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from .base import SnapshotEnv


class AtariEnv(SnapshotEnv):
    action_type = "discrete"

    def __init__(
        self,
        game: str = "ALE/Breakout-v5",
        frameskip: int = 4,
        full_action_space: bool = False,
        max_episode_steps: int = 2000,
        auto_fire: bool = True,
        **_: Any,
    ):
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        self.env = gym.make(
            game,
            frameskip=frameskip,
            repeat_action_probability=0.0,
            full_action_space=full_action_space,
        )
        self.num_actions = int(self.env.action_space.n)
        self.action_dim = 1
        self.max_episode_steps = max_episode_steps
        self.auto_fire = auto_fire
        meanings = self.env.unwrapped.get_action_meanings()
        self._fire = meanings.index("FIRE") if "FIRE" in meanings else None
        self._t = 0
        self._lives = 0
        self._last_obs: np.ndarray | None = None
        self._last_info: Dict[str, Any] = {}

    @property
    def ale(self):
        return self.env.unwrapped.ale

    def _maybe_fire(self, obs, info):
        """Breakout needs FIRE to launch the ball after reset / losing a life."""
        if self.auto_fire and self._fire is not None:
            obs, _, term, trunc, info = self.env.step(self._fire)
        return obs, info

    def reset(self, seed: int | None = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed)
        obs, info = self._maybe_fire(obs, info)
        self._t = 0
        self._lives = int(self.ale.lives())
        self._last_obs = np.asarray(obs, dtype=np.uint8)
        self._last_info = dict(info)
        return self._last_obs, self._last_info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        self._t += 1
        lives = int(self.ale.lives())
        info = dict(info)
        info["life_lost"] = lives < self._lives
        if info["life_lost"] and not terminated:
            obs, _ = self._maybe_fire(obs, info)
        self._lives = lives
        truncated = bool(truncated or self._t >= self.max_episode_steps)
        self._last_obs = np.asarray(obs, dtype=np.uint8)
        self._last_info = info
        return self._last_obs, float(reward), bool(terminated), truncated, info

    def snapshot(self):
        return {
            "ale": self.ale.cloneState(),
            "t": self._t,
            "lives": self._lives,
            "obs": None if self._last_obs is None else self._last_obs.copy(),
            "info": dict(self._last_info),
        }

    def restore(self, state) -> None:
        self.ale.restoreState(state["ale"])
        self._t = state["t"]
        self._lives = state["lives"]
        self._last_obs = state["obs"]
        self._last_info = state["info"]

    def sample_action(self, rng: np.random.Generator):
        return int(rng.integers(self.num_actions))

    def close(self) -> None:
        self.env.close()
