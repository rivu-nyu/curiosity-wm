"""Cross-Entropy Method planning in the world model's latent space + MPC loop.

Objectives
----------
* ``goal``   : minimise MSE between the predicted final latent and the goal-image latent (PushT).
* ``reward`` : maximise the sum of rewards predicted by the WM reward head (Atari).

Continuous actions use a Gaussian sampling distribution; discrete actions use a
categorical distribution per (timestep, frameskip slot).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from ..envs.base import SnapshotEnv
from ..models.world_model import WorldModel
from ..exploration.tree_search import state_vector
from ..utils import resize_frame


class CEMPlanner:
    def __init__(
        self,
        wm: WorldModel,
        env: SnapshotEnv,
        frameskip: int,
        horizon: int = 5,
        num_samples: int = 300,
        topk: int = 30,
        iters: int = 10,
        objective: str = "goal",
        init_std: float = 0.5,
        device: str | torch.device = "cpu",
    ):
        self.wm, self.env = wm, env
        self.frameskip, self.horizon = frameskip, horizon
        self.num_samples, self.topk, self.iters = num_samples, topk, iters
        self.objective = objective
        self.init_std = init_std
        self.device = torch.device(device)
        self.discrete = env.action_type == "discrete"
        self.base_dim = env.wm_action_dim
        if objective == "reward" and not wm.use_reward_head:
            raise ValueError("objective='reward' needs a world model trained with model.reward_head=true")

    # ------------------------------------------------------------------ objective
    def _cost(self, z_pred: torch.Tensor, z_goal: Optional[torch.Tensor]) -> torch.Tensor:
        """z_pred: (S, T, N, D) -> cost per sample (S,)."""
        if self.objective == "goal":
            final = ((z_pred[:, -1] - z_goal) ** 2).mean(dim=(-1, -2))
            # small shaping term: intermediate frames should also move toward the goal
            inter = ((z_pred - z_goal.unsqueeze(1)) ** 2).mean(dim=(-1, -2, -3))
            return final + 0.1 * inter
        return -self.wm.predict_reward(z_pred).sum(dim=1)

    # ------------------------------------------------------------------ sampling
    def _sample(self, params, n):
        T, fs, A = self.horizon, self.frameskip, self.base_dim
        if self.discrete:
            probs = params                                                  # (T, fs, A)
            idx = torch.multinomial(probs.reshape(-1, A), n, replacement=True)  # (T*fs, n)
            idx = idx.T.reshape(n, T, fs)
            acts = torch.nn.functional.one_hot(idx, A).float()             # (n, T, fs, A)
            return acts.reshape(n, T, fs * A), idx
        mu, std = params
        acts = mu + std * torch.randn(n, T, fs * A, device=self.device)
        return acts.clamp(-1.0, 1.0), None

    @torch.no_grad()
    def plan(self, z_hist: torch.Tensor, hist_actions: torch.Tensor, z_goal: Optional[torch.Tensor] = None):
        """Return the best WM action sequence of shape (horizon, fs*A)."""
        T, fs, A = self.horizon, self.frameskip, self.base_dim
        if self.discrete:
            params = torch.full((T, fs, A), 1.0 / A, device=self.device)
        else:
            params = (torch.zeros(T, fs * A, device=self.device), torch.full((T, fs * A), self.init_std, device=self.device))
        best, best_cost = None, float("inf")
        for _ in range(self.iters):
            acts, idx = self._sample(params, self.num_samples)
            zh = z_hist.expand(self.num_samples, *z_hist.shape[1:])
            ha = hist_actions.expand(self.num_samples, *hist_actions.shape[1:])
            z_pred = self.wm.rollout(zh, acts, ha)
            cost = self._cost(z_pred, z_goal)
            top = torch.topk(-cost, self.topk).indices
            if cost[top[0]].item() < best_cost:
                best_cost, best = cost[top[0]].item(), acts[top[0]].clone()
            if self.discrete:
                counts = torch.nn.functional.one_hot(idx[top], A).float().mean(0)  # (T, fs, A)
                params = 0.7 * counts + 0.3 * params
                params = params / params.sum(-1, keepdim=True)
            else:
                elite = acts[top]
                params = (elite.mean(0), elite.std(0).clamp_min(0.05))
        return best, best_cost


class MPCRunner:
    """Closed-loop evaluation: plan in latent space, execute, re-plan."""

    def __init__(self, planner: CEMPlanner, img_size: int, exec_steps: int = 1):
        self.p = planner
        self.wm, self.env = planner.wm, planner.env
        self.img_size = img_size
        self.exec_steps = exec_steps

    def _encode(self, frames: List[np.ndarray]) -> torch.Tensor:
        x = np.stack([resize_frame(f, self.img_size) for f in frames])[None]
        return self.wm.encode_obs(torch.from_numpy(x).to(self.p.device))

    @torch.no_grad()
    def run_episode(self, seed: int, max_steps: int = 300, reset: bool = True,
                    goal_frame: Optional[np.ndarray] = None,
                    success_fn: Optional[Callable[[dict], bool]] = None,
                    success_check: str = "step", exec_steps: Optional[int] = None) -> Dict:
        """Closed-loop MPC episode.

        reset:      reset the env with ``seed`` (False: start from the env's current state,
                    e.g. after a goal was generated from it).
        goal_frame: goal image (default: the env's own goal, e.g. PushT's target pose).
        success_fn: ``info -> bool``; the episode ends as soon as it returns True
                    (default: the env's ``is_success`` flag at the end of the episode).
        max_steps:  execution budget in environment steps.
        success_check: "step"  - test ``success_fn`` after every environment step;
                       "chunk" - test it only after each executed plan chunk (DINO-WM's MPC
                                 evaluates the reached state after every ``n_taken_actions``).
        exec_steps: world-model steps executed per plan (default: the runner's ``exec_steps``).
        """
        n_exec = self.exec_steps if exec_steps is None else exec_steps
        env, fs, H = self.env, self.p.frameskip, self.wm.num_hist
        if reset:
            obs, info0 = env.reset(seed=seed)
        else:
            obs, info0 = env.last_obs, env.last_info
        goal = goal_frame if goal_frame is not None else (env.goal_frame() if self.p.objective == "goal" else None)
        z_goal = self._encode([goal])[0, 0] if goal is not None else None
        reached = False

        frames, raw_obs = [obs], [obs]
        enc_actions: List[np.ndarray] = []      # per env step (encoded)
        rewards: List[float] = []
        contacts: List[int] = []
        states: List[np.ndarray] = [state_vector(info0)]
        wm_frames, wm_actions = [obs], []       # subsampled every fs steps for the WM history
        total, t, done, info = 0.0, 0, False, {}
        while not done and t < max_steps:
            hist = wm_frames[-H:]
            z_hist = self._encode(hist)
            ha = wm_actions[-(len(hist) - 1):] if len(hist) > 1 else []
            ha_t = torch.as_tensor(np.array(ha, dtype=np.float32).reshape(1, len(ha), -1), device=self.p.device) \
                if ha else torch.zeros(1, 0, fs * env.wm_action_dim, device=self.p.device)
            plan, _ = self.p.plan(z_hist, ha_t, z_goal)
            plan = plan.cpu().numpy()
            for k in range(min(n_exec, len(plan))):
                wm_a = plan[k]
                for j in range(fs):
                    a_vec = wm_a[j * env.wm_action_dim : (j + 1) * env.wm_action_dim]
                    a = env.decode_action(a_vec)
                    obs, r, term, trunc, info = env.step(a)
                    enc_actions.append(env.encode_action(a))
                    raw_obs.append(obs)
                    rewards.append(r)
                    contacts.append(int(info.get("n_contacts", 0)))
                    states.append(state_vector(info))
                    frames.append(obs)
                    total += r
                    t += 1
                    if success_fn is not None and success_check == "step" and success_fn(info):
                        reached = True
                    done = reached or term or trunc or t >= max_steps
                    if done:
                        break
                wm_frames.append(obs)
                wm_actions.append(np.concatenate(enc_actions[-fs:]) if len(enc_actions) >= fs else wm_a)
                if done:
                    break
            if success_fn is not None and success_check == "chunk" and not reached and success_fn(info):
                reached = True
                done = True
        return {
            "return": total,
            "length": t,
            "success": reached if success_fn is not None else bool(info.get("is_success", False)),
            "frames": frames,
            "obs": raw_obs,
            "actions": enc_actions,
            "rewards": rewards,
            "contacts": contacts,
            "states": states,
        }
