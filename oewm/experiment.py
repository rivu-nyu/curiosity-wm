"""Experiment orchestration: run variants x seeds and record one results row per run.

Rows are appended to ``<run_root>/results.csv`` and runs that already have a row are
skipped, so an interrupted sweep can simply be restarted.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")

RESULT_FIELDS = [
    "experiment", "variant", "pipeline", "seed", "success_rate", "mean_return", "eval_protocol", "eval_seed",
    "eval_episodes", "goal_horizon_env_steps", "goal_source", "planner_horizon_wm_steps", "budget_env_steps",
    "transitions",
    "contact_transitions", "contact_coverage", "contact_diversity", "contact_error", "free_error",
    "contact_to_free_ratio", "train_seconds", "eval_seconds", "run_dir",
]


def run_script(name: str, args: Sequence[str], log_path: Optional[str] = None) -> None:
    cmd = [sys.executable, os.path.join(SCRIPTS, name), *args]
    print("$", " ".join(cmd), flush=True)
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a") as log:
            subprocess.run(cmd, check=True, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    else:
        subprocess.run(cmd, check=True, cwd=ROOT, env=env)


def read_results(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def append_result(path: str, row: Dict) -> None:
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def has_result(rows: List[dict], variant: str, seed: int) -> bool:
    return any(r["variant"] == variant and int(r["seed"]) == seed for r in rows)


def data_dirs(run_dir: str) -> List[str]:
    return sorted(d for d in glob.glob(os.path.join(run_dir, "data", "*")) if os.path.isdir(d))


def final_checkpoint(run_dir: str, pipeline: str) -> str:
    if pipeline == "method2":
        iters = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "iter*")),
                       key=lambda p: int(os.path.basename(p)[4:]))
        if not iters:
            raise FileNotFoundError(f"no Method 2 checkpoints in {run_dir}")
        return os.path.join(iters[-1], "best.pt")
    return os.path.join(run_dir, "checkpoints", "best.pt")


def analyse_run(cfg: dict, run_dir: str, ckpt: str, eval_data: Optional[Sequence[str]], device: str = "auto") -> Dict:
    """Coverage of the run's own training data + contact/free prediction error."""
    from .analysis.coverage import dataset_coverage
    from .analysis.prediction_error import contact_prediction_error
    from .data.dataset import TrajectoryDataset
    from .trainer import load_checkpoint
    from .utils import get_device

    cov = dataset_coverage(data_dirs(run_dir)).as_dict()
    out = {k: cov[k] for k in ("transitions", "contact_transitions", "contact_coverage", "contact_diversity")}
    dev = get_device(device)
    wm = load_checkpoint(ckpt, dev)
    m = cfg["model"]
    try:
        ds = TrajectoryDataset(list(eval_data) if eval_data else data_dirs(run_dir), num_hist=m["num_hist"],
                               num_pred=m.get("num_pred", 1), frameskip=m["frameskip"])
        out.update(contact_prediction_error(wm, ds, dev, max_batches=cfg.get("analysis", {}).get("max_batches", 200)))
    except (FileNotFoundError, ValueError) as e:
        print(f"[analyse_run] prediction-error analysis skipped: {e}")
    return out


def run_variant(exp: dict, variant: str, spec: dict, seed: int, results_path: str, device: str = "auto") -> Dict:
    """Run one (variant, seed): data collection + WM training (Method 1 or 2) + evaluation."""
    from .utils import load_config

    run_dir = os.path.join(exp["run_root"], variant, f"seed{seed}")
    overrides = [f"seed={seed}", f"run_dir={run_dir}", *exp.get("overrides", []), *spec.get("overrides", [])]
    config = spec.get("config", exp["base_config"])
    pipeline = spec.get("pipeline", "method1")
    log = os.path.join(run_dir, "run.log")
    t0 = time.time()
    if pipeline == "method1":
        run_script("collect_data.py", ["--config", config, *overrides], log)
        run_script("train_wm.py", ["--config", config, "--device", device, *overrides], log)
    elif pipeline == "method2":
        run_script("iterative_train.py", ["--config", config, "--device", device, *overrides], log)
    elif pipeline == "train_only":  # e.g. controlled subsets: data already in place
        run_script("train_wm.py", ["--config", config, "--device", device, "--data", *spec["data"], *overrides], log)
    else:
        raise ValueError(f"unknown pipeline {pipeline!r}")
    train_seconds = time.time() - t0

    ckpt = final_checkpoint(run_dir, pipeline)
    eval_dir = os.path.join(run_dir, "eval")
    plan_args = ["--config", config, "--ckpt", ckpt, "--device", device, "--seed", str(seed), "--out", eval_dir]
    if exp.get("eval_episodes"):
        plan_args += ["--episodes", str(exp["eval_episodes"])]
    run_script("plan.py", [*plan_args, *overrides], log)
    with open(os.path.join(eval_dir, "results.json")) as f:
        ev = json.load(f)

    cfg = load_config(config, overrides)
    details = ev.get("protocol_details", {})
    row = {
        "experiment": exp.get("name", ""), "variant": variant, "pipeline": pipeline, "seed": seed,
        "success_rate": ev["success_rate"], "mean_return": "" if ev.get("mean_return") is None else ev["mean_return"],
        "eval_protocol": ev.get("eval_protocol", ""), "eval_seed": ev.get("eval_seed", ""),
        "eval_episodes": ev.get("episodes", ""),
        "goal_horizon_env_steps": details.get("goal_horizon_env_steps", ""),
        "goal_source": details.get("goal_source", ""),
        "planner_horizon_wm_steps": details.get("planner_horizon_wm_steps", ""),
        "budget_env_steps": details.get("budget_env_steps", ""),
        "train_seconds": round(train_seconds, 1), "eval_seconds": round(ev["eval_seconds"], 1), "run_dir": run_dir,
    }
    data_for_cov = spec.get("data")
    if data_for_cov:  # train_only: coverage of the provided subset
        from .analysis.coverage import dataset_coverage

        cov = dataset_coverage(data_for_cov).as_dict()
        row.update({k: cov[k] for k in ("transitions", "contact_transitions", "contact_coverage", "contact_diversity")})
        row.update({k: v for k, v in analyse_run(cfg, run_dir, ckpt, exp.get("eval_data") or data_for_cov, device).items()
                    if k not in ("transitions", "contact_transitions", "contact_coverage", "contact_diversity")})
    else:
        row.update(analyse_run(cfg, run_dir, ckpt, exp.get("eval_data"), device))
    append_result(results_path, row)
    return row
