#!/usr/bin/env python
"""Method 2 ("Ideal WM"): alternate world-model training and planning.

    iteration 0 : collect exploration data (Method 1 collector) -> train WM
    iteration k : plan with the current WM (CEM-MPC) in the real env, store the executed
                  planned trajectories (+ exploratory branches around them), fine-tune WM
                  on all data collected so far.

Example:
    python scripts/iterative_train.py --config configs/pusht.yaml iterative.iterations=5
"""
import argparse
import json
import os

import numpy as np

from oewm.data import ExplorationCollector
from oewm.envs import make_env
from oewm.trainer import build_datasets, build_world_model, train_world_model
from oewm.utils import get_device, load_config, resize_frame, save_config, save_video, seed_everything

from plan import build_runner  # noqa: E402  (scripts/ is on sys.path when run directly)


def save_planned(collector: ExplorationCollector, res: dict, out_dir: str, name: str) -> None:
    if len(res["actions"]) < 1:
        return
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, f"{name}.npz"),
        obs=np.stack([resize_frame(o, collector.img_size) for o in res["obs"]]).astype(np.uint8),
        actions=np.stack(res["actions"]).astype(np.float32),
        rewards=np.asarray(res["rewards"], dtype=np.float32),
        contacts=np.asarray(res["contacts"], dtype=np.int16),
        states=np.stack(res["states"]).astype(np.float32),
        kind=np.asarray("planned"),
    )


def refresh_neural_scorer(collector: ExplorationCollector, cfg: dict, score_dir: str, run_dir: str,
                          it: int, device) -> ExplorationCollector:
    """Train the neural action scorer on all logged lookahead scores and swap it in."""
    from oewm.exploration.neural_scorer import NeuralActionScorer, save_score_net, train_score_net
    from oewm.exploration.score_log import load_score_logs

    try:
        logs = load_score_logs(score_dir)
    except FileNotFoundError:
        print("   no score logs yet; keeping the lookahead scorer")
        return collector
    ns = cfg.get("neural_scorer", {})
    old = collector.scorer
    net, metrics = train_score_net(logs, action_dim=logs["actions"].shape[-1], img_size=ns.get("img_size", 64),
                                   epochs=ns.get("epochs", 20), batch_size=ns.get("batch_size", 128),
                                   lr=float(ns.get("lr", 3e-4)), device=device, seed=cfg.get("seed", 0) + it)
    save_score_net(net, os.path.join(run_dir, "checkpoints", "scorer", f"iter{it}.pt"), metrics)
    c = cfg["collect"]
    scorer = NeuralActionScorer(
        collector.env, net=net, n_proposals=ns.get("n_proposals", 64), verify_topk=ns.get("verify_topk", 4),
        device=device, optimal_fn=old.optimal_fn, explore_fn=old.explore_fn, n_candidates=old.n_candidates,
        action_repeat=old.action_repeat, local_radius=old.local_radius, seed=cfg.get("seed", 0) + it,
    )
    scorer.log = old.log  # keep logging verified scores so the scorer improves every iteration
    print(f"   neural scorer trained on {len(logs['frames'])} states: {metrics}")
    return ExplorationCollector(collector.env, cfg, seed=cfg.get("seed", 0) + it, scorer=scorer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-collect", action="store_true", help="reuse <run_dir>/data/explore if it exists")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    it_cfg = cfg["iterative"]
    seed_everything(cfg.get("seed", 0))
    device = get_device(args.device)
    run_dir = cfg["run_dir"]
    save_config(cfg, os.path.join(run_dir, "config.yaml"))
    explore_dir = os.path.join(run_dir, "data", "explore")

    env = make_env(cfg["env"])
    collector = ExplorationCollector(env, cfg, seed=cfg.get("seed", 0))
    use_neural = bool(it_cfg.get("neural_scorer", False))
    score_dir = os.path.join(run_dir, "scorer_logs")
    if use_neural:
        collector.enable_score_logging(score_dir, img_size=cfg.get("neural_scorer", {}).get("img_size", 64))

    # ---------------- iteration 0: exploration data + initial WM
    if not (args.skip_collect and os.path.isdir(explore_dir)):
        print("== iteration 0: exploratory data collection")
        collector.run(explore_dir, cfg["collect"]["n_episodes"], start_seed=cfg.get("seed", 0))
    data_dirs = [explore_dir]
    train_set, val_set = build_datasets(data_dirs, cfg)
    wm = build_world_model(cfg, train_set.wm_action_dim, device)
    ckpt_dir = os.path.join(run_dir, "checkpoints", "iter0")
    train_world_model(wm, train_set, val_set, cfg, ckpt_dir, device, epochs=it_cfg["initial_epochs"], tag="it0 ")

    history = []
    for it in range(1, it_cfg["iterations"] + 1):
        if use_neural:
            print(f"== iteration {it}: training neural action scorer")
            collector = refresh_neural_scorer(collector, cfg, score_dir, run_dir, it, device)
        print(f"== iteration {it}: planning with current WM")
        wm.eval()
        runner = build_runner(cfg, wm, env, device)
        plan_dir = os.path.join(run_dir, "data", f"planned_iter{it}")
        returns = []
        for ep in range(it_cfg["plan_episodes"]):
            seed = 1_000 * it + ep
            res = runner.run_episode(seed=seed, max_steps=cfg["plan"]["max_steps"])
            returns.append(res["return"])
            save_planned(collector, res, plan_dir, f"it{it:02d}ep{ep:04d}_plan")
            if ep == 0:
                save_video(res["frames"], os.path.join(run_dir, "eval", f"iter{it}_episode0.gif"))
        # optional: exploratory branches around fresh states for extra coverage
        if it_cfg.get("explore_episodes", 0) > 0:
            collector.run(os.path.join(run_dir, "data", f"explore_iter{it}"), it_cfg["explore_episodes"],
                          start_seed=100_000 * it, prefix=f"it{it:02d}ep")
            data_dirs.append(os.path.join(run_dir, "data", f"explore_iter{it}"))
            if collector.scorer.log is not None:
                collector.scorer.log.flush()
        data_dirs.append(plan_dir)
        mean_ret = float(np.mean(returns)) if returns else 0.0
        print(f"   planning mean return: {mean_ret:.3f}")

        print(f"== iteration {it}: fine-tuning WM on {len(data_dirs)} data dirs")
        train_set, val_set = build_datasets(data_dirs, cfg)
        ckpt_dir = os.path.join(run_dir, "checkpoints", f"iter{it}")
        losses = train_world_model(wm, train_set, val_set, cfg, ckpt_dir, device,
                                   epochs=it_cfg["epochs_per_iter"], tag=f"it{it} ")
        history.append({"iteration": it, "plan_mean_return": mean_ret, **losses})
        with open(os.path.join(run_dir, "iterative_history.json"), "w") as f:
            json.dump(history, f, indent=2)
    env.close()
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
