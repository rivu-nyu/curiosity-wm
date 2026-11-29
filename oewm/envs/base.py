"""Environment interface used by the exploration / data collection code.

Every environment must support *snapshot / restore* so that the action scorer and the
tree-based local search can try candidate actions and then rewind the simulator.
"""
from __future__ import annotations

import abc
from typing import Any, Dict, Tuple

import numpy as np


class SnapshotEnv(abc.ABC):
    """Minimal environment API with simulator state cloning.

    Observations returned by :meth:`reset` / :meth:`step` are raw RGB frames
    (``H x W x 3`` uint8). Extra signals (agent position, contacts, ...) go in ``info``.
    """

    #: "continuous" or "discrete"
    action_type: str = "continuous"
    #: dimensionality of a single (continuous) action, or number of discrete actions
    action_dim: int = 1
    num_actions: int = 0

    @abc.abstractmethod
    def reset(self, seed: int | None = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        ...

    @abc.abstractmethod
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        ...

    @abc.abstractmethod
    def snapshot(self) -> Any:
        """Return an opaque object capturing the full simulator state."""

    @abc.abstractmethod
    def restore(self, state: Any) -> None:
        """Restore a state returned by :meth:`snapshot`."""

    @abc.abstractmethod
    def sample_action(self, rng: np.random.Generator):
        ...

    # ------------------------------------------------------------------ action encoding
    def encode_action(self, action) -> np.ndarray:
        """Map an env action to the vector fed to the world model (normalised / one-hot)."""
        if self.action_type == "discrete":
            v = np.zeros(self.num_actions, dtype=np.float32)
            v[int(action)] = 1.0
            return v
        return np.asarray(action, dtype=np.float32)

    def decode_action(self, vec: np.ndarray):
        """Inverse of :meth:`encode_action` (argmax for discrete actions)."""
        if self.action_type == "discrete":
            return int(np.argmax(vec))
        return np.asarray(vec, dtype=np.float32)

    @property
    def wm_action_dim(self) -> int:
        return self.num_actions if self.action_type == "discrete" else self.action_dim

    @property
    def last_obs(self) -> np.ndarray:
        return self._last_obs  # type: ignore[attr-defined]

    @property
    def last_info(self) -> Dict[str, Any]:
        return getattr(self, "_last_info", {})

    def goal_frame(self) -> np.ndarray | None:
        """Optional goal image for goal-conditioned planning (PushT)."""
        return None

    def set_state(self, state: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Place the simulator in a low-dimensional state (PushT: agent_x, agent_y, block_x,
        block_y, block_angle) with zero velocities; returns (obs, info). Needed for
        dataset-goal evaluation (DINO-WM protocol)."""
        raise NotImplementedError(f"{type(self).__name__} does not support set_state")

    def close(self) -> None:
        pass
