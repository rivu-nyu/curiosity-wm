"""Long-horizon planning evaluation (Finding 10).

Four different "horizons" are kept separate:

* **Goal-generation horizon** ``H_goal`` (25 / 50 / 100): the goal is the state reached after
  executing ``H_goal`` environment steps of a reference behaviour from the start state, as in
  DINO-WM's PushT evaluation. Larger ``H_goal`` = goals further from the start.
* **Execution budget**: the planner may act for ``budget_factor * H_goal`` environment steps.
* **Planner search horizon**: ``plan.horizon`` world-model steps optimised by CEM (fixed).
* **Model prediction horizon**: ``plan.horizon * model.frameskip`` environment steps
  predicted per plan (fixed).

Success: the object reaches the goal pose within ``pos_tol`` (workspace units) and
``angle_tol`` (degrees) at any step within the budget.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from ..envs.base import SnapshotEnv


@dataclass
class Goal:
    frame: np.ndarray
    block_pos: np.ndarray
    block_angle: float
    displacement: float          # how far the reference behaviour moved the object


def reference_action(env: SnapshotEnv, rng: np.random.Generator, push_prob: float = 0.7):
    """Reference behaviour for goal generation: pushes toward/through the object with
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


def make_goal(env: SnapshotEnv, horizon: int, rng: np.random.Generator, min_displacement: float = 10.0,
              max_tries: int = 10, push_prob: float = 0.7) -> Goal:
    """Roll out ``horizon`` reference steps from the current state, record the reached state
    as goal, then restore the start state. Retries until the object actually moved."""
    root = env.snapshot()
    start_pos = np.asarray(env.last_info["block_pos"], np.float32)
    best: Optional[Goal] = None
    for _ in range(max_tries):
        for _ in range(horizon):
            obs, _, term, trunc, info = env.step(reference_action(env, rng, push_prob))
            if term or trunc:
                break
        info = env.last_info
        g = Goal(frame=env.last_obs.copy(), block_pos=np.asarray(info["block_pos"], np.float32).copy(),
                 block_angle=float(info["block_angle"]),
                 displacement=float(np.linalg.norm(np.asarray(info["block_pos"]) - start_pos)))
        env.restore(root)
        if best is None or g.displacement > best.displacement:
            best = g
        if g.displacement >= min_displacement:
            break
    return best


def pose_success_fn(goal: Goal, pos_tol: float = 20.0, angle_tol_deg: float = 15.0) -> Callable[[dict], bool]:
    tol = np.deg2rad(angle_tol_deg)

    def fn(info: dict) -> bool:
        if "block_pos" not in info:
            return False
        dp = np.linalg.norm(np.asarray(info["block_pos"]) - goal.block_pos)
        da = abs(np.angle(np.exp(1j * (info["block_angle"] - goal.block_angle))))
        return bool(dp < pos_tol and da < tol)

    return fn


def evaluate_horizons(runner, horizons: List[int], n_episodes: int, seed: int = 0, budget_factor: float = 2.0,
                      pos_tol: float = 20.0, angle_tol_deg: float = 15.0, seed_base: int = 20_000_000,
                      log_fn=print) -> Dict[int, Dict]:
    """Success per goal horizon. The same start states and goals are used for every model
    evaluated with the same ``seed`` (goals depend only on the env and the seed)."""
    env = runner.env
    out = {}
    for H in horizons:
        rng = np.random.default_rng(seed_base + 1000 * seed + H)
        succ, lengths, disp = [], [], []
        for ep in range(n_episodes):
            env.reset(seed=seed_base + seed * 10_000 + H * 100 + ep)
            goal = make_goal(env, H, rng)
            res = runner.run_episode(seed=0, reset=False, goal_frame=goal.frame,
                                     success_fn=pose_success_fn(goal, pos_tol, angle_tol_deg),
                                     max_steps=int(budget_factor * H))
            succ.append(res["success"])
            lengths.append(res["length"])
            disp.append(goal.displacement)
        out[H] = {"success_rate": float(np.mean(succ)), "episodes": n_episodes,
                  "mean_length": float(np.mean(lengths)), "mean_goal_displacement": float(np.mean(disp)),
                  "budget_steps": int(budget_factor * H)}
        log_fn(f"horizon {H}: success {out[H]['success_rate']:.3f} over {n_episodes} episodes")
    return out


def retention(results: Dict[int, Dict], base: int) -> Dict[int, float]:
    """Success at each horizon divided by success at ``base``."""
    b = results[base]["success_rate"]
    return {h: (r["success_rate"] / b if b > 0 else float("nan")) for h, r in results.items()}
