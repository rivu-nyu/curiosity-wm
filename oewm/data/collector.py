"""Online exploratory data collection (Method 1).

For every episode, starting from ``S_0``:

1. Build a greedy plan over a local window with the action scorer, then refine it with the
   tree-based local search. Branches explored by the search are stored as suboptimal paths.
2. From the current state, take the best *exploratory* action (not the optimal one) and
   follow it with a short exploratory path; store it as a suboptimal path, then rewind.
3. Execute the first ``execute_steps`` actions of the optimal plan in the real environment
   and append them to the optimal trajectory.

Both optimal and suboptimal trajectories are written to disk and used to train the WM.
Each file also stores per-step contact counts and low-dimensional states so that the
contact-coverage analyses (Finding 8) can be run on any dataset.
"""
from __future__ import annotations

import glob
import os
from typing import List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from ..envs.base import SnapshotEnv
from ..exploration import ActionScorer, LocalTreeSearch, Trajectory, get_reward_fn
from ..exploration.score_log import ScoreLog
from ..utils import resize_frame


def build_scorer(env: SnapshotEnv, cfg: dict, seed: int = 0) -> ActionScorer:
    """Lookahead scorer (default) or neural scorer (``collect.scorer: neural``)."""
    c = cfg["collect"]
    explore_kwargs = dict(c.get("explore_kwargs", {}) or {})
    if c["explore_reward"] == "rnd":
        explore_kwargs.setdefault("seed", seed)
    common = dict(
        optimal_fn=get_reward_fn(c["optimal_reward"]),
        explore_fn=get_reward_fn(c["explore_reward"], **explore_kwargs),
        n_candidates=c.get("n_candidates", 16),
        action_repeat=c.get("action_repeat", 1),
        local_radius=c.get("local_radius", 60.0),
        seed=seed,
    )
    if c.get("scorer", "lookahead") == "neural":
        from ..exploration.neural_scorer import NeuralActionScorer, load_score_net

        ckpt = c.get("scorer_ckpt")
        if not ckpt or not os.path.exists(ckpt):
            raise FileNotFoundError("collect.scorer=neural needs collect.scorer_ckpt (train it with scripts/train_scorer.py)")
        ns = cfg.get("neural_scorer", {})
        return NeuralActionScorer(env, net=load_score_net(ckpt), n_proposals=ns.get("n_proposals", 64),
                                  verify_topk=ns.get("verify_topk", 4), **common)
    return ActionScorer(env, **common)


class ExplorationCollector:
    def __init__(self, env: SnapshotEnv, cfg: dict, seed: int = 0, scorer: Optional[ActionScorer] = None):
        c = cfg["collect"]
        self.env = env
        self.cfg = c
        self.img_size = int(cfg["model"]["img_size"])
        self.scorer = scorer or build_scorer(env, cfg, seed)
        self.tree = LocalTreeSearch(self.scorer, window=c.get("window", 8), n_branches=c.get("n_branches", 4), seed=seed)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ helpers
    def _observe(self, obs) -> None:
        """Feed executed frames to stateful intrinsic rewards (RND)."""
        hook = getattr(self.scorer.explore_fn, "observe", None)
        if hook is not None:
            hook(obs)

    def enable_score_logging(self, out_dir: str, img_size: int = 64) -> ScoreLog:
        self.scorer.log = ScoreLog(out_dir, img_size=img_size)
        return self.scorer.log

    # ------------------------------------------------------------------ pieces
    def exploratory_path(self, length: int) -> Trajectory:
        """Best exploratory action, then a short greedy-exploratory path; rewinds afterwards."""
        root = self.env.snapshot()
        traj = Trajectory.start(self.env.last_obs, self.env.last_info, "suboptimal")
        for _ in range(length):
            sel = self.scorer.select()
            prev, obs, r, info, done = self.scorer.simulate(sel.exploratory)
            traj.add(sel.exploratory, obs, r, info)
            if done:
                break
        self.env.restore(root)
        return traj

    def random_path(self, length: int) -> Trajectory:
        root = self.env.snapshot()
        traj = Trajectory.start(self.env.last_obs, self.env.last_info, "random")
        for _ in range(length):
            a = self.env.sample_action(self.rng)
            prev, obs, r, info, done = self.scorer.simulate(a)
            traj.add(a, obs, r, info)
            if done:
                break
        self.env.restore(root)
        return traj

    # ------------------------------------------------------------------ episode
    def random_episode(self, seed: int) -> Tuple[Trajectory, List[Trajectory]]:
        """Baseline data (``collect.mode: random``): uniformly random actions, no scorer."""
        obs, info = self.env.reset(seed=seed)
        traj = Trajectory.start(obs, info, "random")
        local = getattr(self.env, "sample_local_action", None)
        for _ in range(self.cfg.get("max_steps", 300)):
            a = local(self.rng, self.cfg.get("local_radius", 60.0)) if local else self.env.sample_action(self.rng)
            obs, r, term, trunc, info = self.env.step(a)
            traj.add(a, obs, r, info)
            if term or trunc:
                break
        return traj, []

    def collect_episode(self, seed: int) -> Tuple[Trajectory, List[Trajectory]]:
        c = self.cfg
        if c.get("mode", "explore") == "random":
            return self.random_episode(seed)
        obs, info = self.env.reset(seed=seed)
        self._observe(obs)
        main = Trajectory.start(obs, info, "optimal")
        subs: List[Trajectory] = []
        execute_steps = c.get("execute_steps", 4)
        explore_every = c.get("explore_every", 4)
        explore_len = c.get("explore_len", 6)
        random_prob = c.get("random_path_prob", 0.0)
        use_tree = c.get("use_tree_search", True)
        max_steps = c.get("max_steps", 300)

        done, t = False, 0
        while not done and t < max_steps:
            if use_tree:
                plan, branches = self.tree.search()
                subs.extend(b for b in branches if len(b) > 0)
            else:
                plan = [self.scorer.select().optimal]

            if t % explore_every == 0:
                subs.append(self.exploratory_path(explore_len))
                if self.rng.random() < random_prob:
                    subs.append(self.random_path(explore_len))

            for a in plan[:execute_steps]:
                _, obs, r, info, done = self.scorer.simulate(a)
                main.add(a, obs, r, info)
                self._observe(obs)
                t += 1
                if done or t >= max_steps:
                    done = True
                    break
        return main, subs

    # ------------------------------------------------------------------ io
    def to_arrays(self, traj: Trajectory) -> dict:
        return trajectory_arrays(traj, self.env, self.img_size)

    def save(self, traj: Trajectory, out_dir: str, name: str) -> Optional[str]:
        if len(traj) < 1:
            return None
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{name}.npz")
        np.savez_compressed(path, **self.to_arrays(traj))
        return path

    def run(self, out_dir: str, n_episodes: int, start_seed: int = 0, prefix: str = "ep") -> dict:
        stats = {"optimal": 0, "suboptimal": 0, "transitions": 0, "contact_transitions": 0, "returns": []}
        offset = len(glob.glob(os.path.join(out_dir, f"{prefix}*_opt.npz")))
        for ep in tqdm(range(n_episodes), desc="collect"):
            main, subs = self.collect_episode(seed=start_seed + ep)
            idx = offset + ep
            self.save(main, out_dir, f"{prefix}{idx:05d}_opt")
            for k, s in enumerate(subs):
                self.save(s, out_dir, f"{prefix}{idx:05d}_sub{k:03d}")
            stats["optimal"] += 1
            stats["suboptimal"] += len(subs)
            for tr in [main, *subs]:
                stats["transitions"] += len(tr)
                stats["contact_transitions"] += int(np.sum(np.asarray(tr.contacts) > 0))
            stats["returns"].append(float(sum(main.rewards)))
        if self.scorer.log is not None:
            self.scorer.log.flush()
        stats["contact_coverage"] = stats["contact_transitions"] / max(stats["transitions"], 1)
        return stats


def trajectory_arrays(traj: Trajectory, env: SnapshotEnv, img_size: int) -> dict:
    """Serialise a trajectory (frames resized for the WM, actions encoded)."""
    return {
        "obs": np.stack([resize_frame(o, img_size) for o in traj.obs]).astype(np.uint8),
        "actions": np.stack([env.encode_action(a) for a in traj.actions]).astype(np.float32),
        "rewards": np.asarray(traj.rewards, dtype=np.float32),
        "contacts": np.asarray(traj.contacts, dtype=np.int16),
        "states": np.stack(traj.states).astype(np.float32) if traj.states else np.zeros((0, 5), np.float32),
        "kind": np.asarray(traj.kind),
    }
