#!/usr/bin/env python
"""Collect Breakout episode returns from DreamerV3 log dirs into a results CSV.

DreamerV3 writes ``metrics.jsonl`` in each logdir. We read the per-episode return
(``episode/score`` by default; evaluation runs may log ``eval_episode/score``), keep the
episodes logged within the agent-step budget, and report the mean of the final
``--last`` episodes. Log dir names from ``run_breakout.sh`` encode the setting:
``breakout_f<fraction>_<mask>_<regions>_s<seed>``.

    python -m dreamerv3_explore.collect_scores runs/dreamer --out runs/dreamer/results.csv
    python scripts/analyze_results.py runs/dreamer/results.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re

import numpy as np

NAME = re.compile(r"breakout_(?:(?P<protocol>atari100k)_)?f(?P<fraction>[\d.]+)_(?P<mask>none|soft|hard)"
                  r"_(?P<regions>nohud|hud|whole)_s(?P<seed>\d+)")
PROTOCOL_KEYS = ["protocol", "steps", "envs", "train_ratio", "repeat", "sticky", "actions", "gray"]


def read_scores(logdir: str, key: str, budget: float):
    path = os.path.join(logdir, "metrics.jsonl")
    if not os.path.exists(path):
        return []
    scores = []
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if key in rec and float(rec.get("step", 0)) <= budget:
                scores.append(float(rec[key]))
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--key", default="episode/score")
    ap.add_argument("--budget", type=float, default=1e5, help="agent-step budget summed over envs")
    ap.add_argument("--last", type=int, default=20, help="average over the final N episodes")
    args = ap.parse_args()

    rows = []
    for d in sorted(glob.glob(os.path.join(args.root, "*"))):
        m = NAME.search(os.path.basename(d))
        if not m:
            continue
        scores = read_scores(d, args.key, args.budget)
        if not scores:
            print(f"[skip] {d}: no '{args.key}' entries")
            continue
        frac, mask, regions = float(m["fraction"]), m["mask"], m["regions"]
        variant = "vanilla" if frac == 0 else f"explore{int(frac * 100)}_{regions}_{mask}"
        if m["protocol"]:
            variant = f"{m['protocol']}_{variant}"
        proto = {}
        pfile = os.path.join(d, "curiositywm_protocol.json")
        if os.path.exists(pfile):
            with open(pfile) as f:
                proto = json.load(f)
        rows.append({
            "experiment": "breakout", "variant": variant, "pipeline": "dreamerv3", "seed": int(m["seed"]),
            "success_rate": "", "mean_return": float(np.mean(scores[-args.last:])), "run_dir": d,
            **{f"protocol_{k}" if k != "protocol" else "eval_protocol": proto.get(k, "") for k in PROTOCOL_KEYS},
        })
        print(f"{variant:28s} seed={m['seed']}  return(last {args.last})={rows[-1]['mean_return']:.2f}  episodes={len(scores)}")

    out = args.out or os.path.join(args.root, "results.csv")
    fields = ["experiment", "variant", "pipeline", "seed", "success_rate", "mean_return", "eval_protocol",
              *[f"protocol_{k}" for k in PROTOCOL_KEYS if k != "protocol"], "run_dir"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
