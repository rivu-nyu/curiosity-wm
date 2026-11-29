"""Goal-reaching evaluation protocol for PushT (Findings 1 and 10), following DINO-WM.

DINO-WM (``plan.py`` / ``planning/mpc.py`` / ``env/pusht/pusht_wrapper.py``) evaluates PushT
planning as follows, and this module reproduces it:

* **Goal source** (``goal_source: dataset``, DINO-WM ``goal_source: dset``): sample a segment of
  ``goal_H * frameskip + 1`` states from held-out trajectories, set the simulator to the first
  state, replay the segment's recorded actions, and use the reached state and frame as goal.
  ``goal_source: rollout`` instead replays a reference behaviour (``reference_action``) from a
  reset state; use it only when no held-out trajectories are available.
* **Goal horizon** ``H = goal_H * frameskip`` environment steps. DINO-WM's PushT default is
  ``goal_H = 5`` with ``frameskip = 5``, i.e. H = 25 - the protocol behind its published 90%.
* **Planner**: MPC with CEM; after each plan, ``exec_steps`` world-model steps are executed
  (DINO-WM ``n_taken_actions = goal_H``) and the reached state is checked (``success_check:
  chunk``). By default the CEM horizon also equals ``goal_H`` (``planner_horizon: match_goal``).
* **Success** (``eval_state``): ``||s[:4] - g[:4]|| < 20`` over agent and block position, and
  block-angle difference ``< pi / 9``.
* **Budget**: at most ``max_chunks`` executed plan chunks (DINO-WM's ``max_iter``).

Four horizons are kept distinct and recorded with every result: the goal-generation horizon
``H``, the planner search horizon (CEM world-model steps), the model prediction horizon
(planner horizon x frameskip environment steps) and the execution budget
(``max_chunks * exec_steps * frameskip`` environment steps).
"""
from __future__ import annotations

import copy
import glob
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from ..envs.base import SnapshotEnv

POS_TOL = 20.0              # DINO-WM pusht_wrapper.eval_state
ANGLE_TOL = np.pi / 9       # DINO-WM pusht_wrapper.eval_state (20 degrees)

DEFAULT_PROTOCOL = {
    "protocol": "goal_horizon",      # goal_horizon | env_target
    "goal_horizon": 25,              # environment steps (= goal_H * frameskip)
    "goal_source": "dataset",        # dataset | rollout
    "goal_data": "runs/heldout/goals",
    "episodes": 50,                  # DINO-WM n_evals
    "seed": 99,                      # DINO-WM plan seed
    "exec_steps": None,              # None -> goal_H (DINO-WM n_taken_actions = goal_H)
    "planner_horizon": "match_goal", # match_goal (DINO-WM) | fixed (use plan.horizon)
    "success_check": "chunk",        # chunk (DINO-WM) | step
    "max_chunks": 2,                 # executed plan chunks before giving up
    "pos_tol": POS_TOL,
    "angle_tol_rad": ANGLE_TOL,
    "planner": {"num_samples": 300, "topk": 30, "iters": 30},   # DINO-WM CEM settings
}


def protocol_config(cfg: dict) -> dict:
    """Merge ``cfg['eval']`` over the defaults (nested ``planner`` merged too)."""
    out = copy.deepcopy(DEFAULT_PROTOCOL)
    user = copy.deepcopy(cfg.get("eval", {}) or {})
    out["planner"].update(user.pop("planner", {}) or {})
    out.update(user)
    return out


@dataclass
class Goal:
    start_state: np.ndarray
    goal_state: np.ndarray
    frame: np.ndarray
    displacement: float          # how far the object moved between start and goal


# ----------------------------------------------------------------------------- success
def state_success_fn(goal_state: np.ndarray, pos_tol: float = POS_TOL,
                     angle_tol: float = ANGLE_TOL) -> Callable[[dict], bool]:
    """DINO-WM ``eval_state``: agent+block position within ``pos_tol``, angle within ``angle_tol``."""
    g = np.asarray(goal_state, dtype=np.float64)

    def fn(info: dict) -> bool:
        if "agent_pos" not in info or "block_pos" not in info:
            return False
        cur = np.array([*np.asarray(info["agent_pos"])[:2], *np.asarray(info["block_pos"])[:2],
                        float(info["block_angle"])], dtype=np.float64)
        pos_diff = np.linalg.norm(g[:4] - cur[:4])
        ang = abs(g[4] - cur[4]) % (2 * np.pi)
        ang = min(ang, 2 * np.pi - ang)
        return bool(pos_diff < pos_tol and ang < angle_tol)

    return fn


def _state_of(env: SnapshotEnv) -> np.ndarray:
    info = env.last_info
    return np.array([*np.asarray(info["agent_pos"])[:2], *np.asarray(info["block_pos"])[:2],
                     float(info["block_angle"])], dtype=np.float32)


# ----------------------------------------------------------------------------- goals
class DatasetGoalSampler:
    """Goals from held-out trajectories (DINO-WM ``goal_source: dset``).

    Each ``.npz`` needs ``states`` (T+1, 5) and encoded ``actions`` (T, A), as written by the
    collector or ``scripts/convert_dino_wm_pusht.py`` (e.g. the DINO-WM validation split).
    """

    def __init__(self, data_dir: str, horizon: int, rng: np.random.Generator):
        files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        self.segments = []
        for f in files:
            with np.load(f, allow_pickle=False) as z:
                if "states" not in z or "actions" not in z:
                    continue
                states, actions = z["states"], z["actions"]
            if len(actions) < horizon or not np.isfinite(states).all():
                continue
            self.segments.append((states, actions))
        if not self.segments:
            raise FileNotFoundError(
                f"no held-out trajectories with >= {horizon} steps and states in {data_dir!r}; "
                "convert the DINO-WM validation split with scripts/convert_dino_wm_pusht.py or "
                "set eval.goal_source=rollout")
        self.horizon, self.rng = horizon, rng

    def sample(self, env: SnapshotEnv) -> Goal:
        states, actions = self.segments[int(self.rng.integers(len(self.segments)))]
        t0 = int(self.rng.integers(len(actions) - self.horizon + 1))
        start = states[t0].astype(np.float64)
        env.set_state(start)
        for a in actions[t0:t0 + self.horizon]:          # replay recorded actions in the simulator
            env.step(env.decode_action(a))
        goal = Goal(start_state=start.astype(np.float32), goal_state=_state_of(env), frame=env.last_obs.copy(),
                    displacement=float(np.linalg.norm(_state_of(env)[2:4] - start[2:4])))
        env.set_state(start)                               # back to the start state
        return goal


def reference_action(env: SnapshotEnv, rng: np.random.Generator, push_prob: float = 0.7):
    """Reference behaviour for ``goal_source: rollout``: pushes toward/through the object with
    probability ``push_prob``, otherwise a random local move."""
    info = env.last_info
    if "block_pos" in info and rng.random() < push_prob:
        block = np.asarray(info["block_pos"], np.float32)
        agent = np.asarray(info["agent_pos"], np.float32)
        d = block - agent
        target = block + 0.5 * d / (np.linalg.norm(d) + 1e-6) * 40.0 + rng.normal(0, 15, 2)
        return np.clip(target, 0, 512).astype(np.float32)
    local = getattr(env, "sample_local_action", None)
    return local(rng, 60.0) if local else env.sample_action(rng)


def rollout_goal(env: SnapshotEnv, horizon: int, rng: np.random.Generator, push_prob: float = 0.7,
                 min_displacement: float = 10.0, max_tries: int = 10) -> Goal:
    """Goal = state after ``horizon`` reference steps from the current state; state restored after.

    Retries (up to ``max_tries``) until the object moved at least ``min_displacement`` units, so
    goals are not trivially equal to the start; keeps the largest displacement otherwise.
    """
    root = env.snapshot()
    start = _state_of(env)
    best: Optional[Goal] = None
    for _ in range(max_tries):
        for _ in range(horizon):
            _, _, term, trunc, _ = env.step(reference_action(env, rng, push_prob))
            if term or trunc:
                break
        g = Goal(start_state=start, goal_state=_state_of(env), frame=env.last_obs.copy(),
                 displacement=float(np.linalg.norm(_state_of(env)[2:4] - start[2:4])))
        env.restore(root)
        if best is None or g.displacement > best.displacement:
            best = g
        if g.displacement >= min_displacement:
            break
    return best


# ----------------------------------------------------------------------------- evaluation
def evaluate_goal_protocol(runner, cfg: dict, horizons: Optional[List[int]] = None, seed: Optional[int] = None,
                           episodes: Optional[int] = None, log_fn=print) -> Dict[int, Dict]:
    """Success rate per goal horizon under the protocol in ``cfg['eval']`` (see module doc).

    ``runner`` is an :class:`~oewm.planning.cem.MPCRunner`; its planner horizon is set per goal
    horizon when ``planner_horizon: match_goal``. The same seed gives the same start states and
    goals for every evaluated model.
    """
    pc = protocol_config(cfg)
    fs = runner.p.frameskip
    horizons = horizons or [int(pc["goal_horizon"])]
    seed = pc["seed"] if seed is None else seed
    n = int(episodes or pc["episodes"])
    env = runner.env
    fixed_h = runner.p.horizon
    results: Dict[int, Dict] = {}
    for H in horizons:
        if H % fs:
            raise ValueError(f"goal horizon {H} must be a multiple of frameskip {fs}")
        goal_H = H // fs
        runner.p.horizon = goal_H if pc["planner_horizon"] == "match_goal" else fixed_h
        exec_steps = int(pc["exec_steps"] or goal_H)
        budget = int(pc["max_chunks"]) * exec_steps * fs
        rng = np.random.default_rng(1_000_003 * (seed + 1) + H)
        sampler = (DatasetGoalSampler(pc["goal_data"], H, rng) if pc["goal_source"] == "dataset" else None)
        succ, lengths, disp = [], [], []
        for ep in range(n):
            env.reset(seed=seed * n + ep + 1)              # DINO-WM eval seeds: seed * n + 1, ...
            goal = sampler.sample(env) if sampler else rollout_goal(env, H, rng)
            res = runner.run_episode(seed=0, reset=False, goal_frame=goal.frame,
                                     success_fn=state_success_fn(goal.goal_state, pc["pos_tol"], pc["angle_tol_rad"]),
                                     success_check=pc["success_check"], exec_steps=exec_steps, max_steps=budget)
            succ.append(res["success"])
            lengths.append(res["length"])
            disp.append(goal.displacement)
        results[H] = {
            "success_rate": float(np.mean(succ)), "episodes": n, "seed": seed,
            "goal_horizon_env_steps": H, "goal_source": pc["goal_source"],
            "planner_horizon_wm_steps": runner.p.horizon,
            "model_prediction_horizon_env_steps": runner.p.horizon * fs,
            "exec_steps_wm": exec_steps, "budget_env_steps": budget, "success_check": pc["success_check"],
            "pos_tol": pc["pos_tol"], "angle_tol_rad": pc["angle_tol_rad"],
            "mean_length": float(np.mean(lengths)), "mean_goal_displacement": float(np.mean(disp)),
            "per_episode_success": [bool(x) for x in succ],
        }
        log_fn(f"goal horizon {H}: success {results[H]['success_rate']:.3f} over {n} episodes "
               f"(planner horizon {runner.p.horizon}, budget {budget} env steps, goals: {pc['goal_source']})")
    runner.p.horizon = fixed_h
    return results


def retention(results: Dict[int, Dict], base: int) -> Dict[int, float]:
    """Success at each horizon divided by success at ``base``."""
    b = results[base]["success_rate"]
    return {h: (r["success_rate"] / b if b > 0 else float("nan")) for h, r in results.items()}
