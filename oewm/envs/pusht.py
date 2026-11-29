"""PushT environment wrapper (``gym-pusht``) with pymunk state snapshot/restore.

Actions are 2-D target positions for the pusher in ``[0, 512]^2``. For the world model
they are normalised to ``[-1, 1]``.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from .base import SnapshotEnv
from ..utils import resize_frame

WORKSPACE = 512.0


class PushTEnv(SnapshotEnv):
    action_type = "continuous"
    action_dim = 2

    def __init__(self, img_size: int = 224, max_episode_steps: int = 300, **_: Any):
        import gymnasium as gym
        import gym_pusht  # noqa: F401  (registers gym_pusht/PushT-v0)

        self.img_size = img_size
        self.max_episode_steps = max_episode_steps
        self.env = gym.make(
            "gym_pusht/PushT-v0",
            obs_type="pixels_agent_pos",
            render_mode="rgb_array",
            observation_width=img_size,
            observation_height=img_size,
        )
        self._t = 0
        self._last_obs: np.ndarray | None = None
        self._last_info: Dict[str, Any] = {}

    # ------------------------------------------------------------------ helpers
    @property
    def _u(self):
        return self.env.unwrapped

    def _n_contacts(self) -> int:
        """Number of contact points between the pusher and the T block right now."""
        u = self._u
        n = 0
        try:
            for sa in u.agent.shapes:
                for sb in u.block.shapes:
                    n += len(sa.shapes_collide(sb).points)
        except Exception:
            pass
        return n

    def _augment_info(self, info: Dict[str, Any], obs: Dict[str, Any]) -> Dict[str, Any]:
        u = self._u
        info = dict(info)
        info["agent_pos"] = np.asarray(obs.get("agent_pos", u.agent.position), dtype=np.float32)
        info["block_pos"] = np.asarray(u.block.position, dtype=np.float32)
        info["block_angle"] = float(u.block.angle)
        info["n_contacts"] = self._n_contacts()
        return info

    def _frame(self, obs) -> np.ndarray:
        frame = obs["pixels"] if isinstance(obs, dict) else obs
        return resize_frame(np.asarray(frame, dtype=np.uint8), self.img_size)

    # ------------------------------------------------------------------ API
    def reset(self, seed: int | None = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed)
        self._t = 0
        self._last_obs = self._frame(obs)
        self._last_info = self._augment_info(info, obs)
        return self._last_obs, self._last_info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), 0.0, WORKSPACE)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._t += 1
        truncated = bool(truncated or self._t >= self.max_episode_steps)
        self._last_obs = self._frame(obs)
        self._last_info = self._augment_info(info, obs)
        return self._last_obs, float(reward), bool(terminated), truncated, self._last_info

    def snapshot(self):
        u = self._u
        return {
            "agent_pos": tuple(u.agent.position),
            "agent_vel": tuple(u.agent.velocity),
            "block_pos": tuple(u.block.position),
            "block_vel": tuple(u.block.velocity),
            "block_angle": float(u.block.angle),
            "block_ang_vel": float(u.block.angular_velocity),
            "t": self._t,
            "obs": None if self._last_obs is None else self._last_obs.copy(),
            "info": dict(self._last_info),
            "latest_action": getattr(u, "latest_action", None),
        }

    def restore(self, state) -> None:
        u = self._u
        u.agent.position = state["agent_pos"]
        u.agent.velocity = state["agent_vel"]
        u.block.position = state["block_pos"]
        u.block.velocity = state["block_vel"]
        u.block.angle = state["block_angle"]
        u.block.angular_velocity = state["block_ang_vel"]
        if hasattr(u, "space"):
            u.space.reindex_shapes_for_body(u.agent)
            u.space.reindex_shapes_for_body(u.block)
        if state.get("latest_action") is not None and hasattr(u, "latest_action"):
            u.latest_action = state["latest_action"]
        self._t = state["t"]
        self._last_obs = state["obs"]
        self._last_info = state["info"]

    def set_state(self, state):
        """Set [agent_x, agent_y, block_x, block_y, block_angle] with zero velocities.

        Uses gym-pusht's ``reset(options={"reset_to_state": ...})`` (the same state layout DINO-WM
        uses); falls back to writing the pymunk bodies directly for older gym-pusht versions.
        """
        state = np.asarray(state, dtype=np.float64)
        try:
            obs, info = self.env.reset(options={"reset_to_state": state})
        except TypeError:
            u = self._u
            u.agent.position, u.agent.velocity = tuple(state[0:2]), (0.0, 0.0)
            u.block.position, u.block.velocity = tuple(state[2:4]), (0.0, 0.0)
            u.block.angle, u.block.angular_velocity = float(state[4]), 0.0
            u.space.reindex_shapes_for_body(u.agent)
            u.space.reindex_shapes_for_body(u.block)
            frame = u.get_obs()["pixels"] if hasattr(u, "get_obs") else self.env.render()
            obs, info = {"pixels": frame, "agent_pos": state[0:2]}, {}
        self._t = 0
        self._last_obs = self._frame(obs)
        self._last_info = self._augment_info(info, obs if isinstance(obs, dict) else {})
        return self._last_obs, self._last_info

    def sample_action(self, rng: np.random.Generator):
        return rng.uniform(0.0, WORKSPACE, size=2).astype(np.float32)

    def sample_local_action(self, rng: np.random.Generator, radius: float = 60.0):
        """Sample a target near the current pusher position (more physically meaningful)."""
        pos = np.asarray(self._u.agent.position, dtype=np.float32)
        return np.clip(pos + rng.uniform(-radius, radius, size=2), 0.0, WORKSPACE).astype(np.float32)

    # ---- normalisation for the world model: [0, 512] <-> [-1, 1]
    def encode_action(self, action) -> np.ndarray:
        return (np.asarray(action, dtype=np.float32) / (WORKSPACE / 2.0)) - 1.0

    def decode_action(self, vec: np.ndarray):
        return np.clip((np.asarray(vec, dtype=np.float32) + 1.0) * (WORKSPACE / 2.0), 0.0, WORKSPACE)

    def goal_frame(self) -> np.ndarray | None:
        """Render the scene with the T block placed at the goal pose."""
        u = self._u
        if not hasattr(u, "goal_pose"):
            return None
        snap = self.snapshot()
        gx, gy, gth = [float(v) for v in u.goal_pose]
        u.block.position = (gx, gy)
        u.block.angle = gth
        u.block.velocity = (0.0, 0.0)
        u.block.angular_velocity = 0.0
        u.space.reindex_shapes_for_body(u.block)
        try:
            frame = u.get_obs()["pixels"] if hasattr(u, "get_obs") else self.env.render()
        except Exception:
            frame = self.env.render()
        frame = resize_frame(np.asarray(frame, dtype=np.uint8), self.img_size)
        self.restore(snap)
        return frame

    def close(self) -> None:
        self.env.close()
