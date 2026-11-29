#!/usr/bin/env python
"""Run an experiment file (variants x seeds) and collect results.csv.

Experiment files live in ``experiments/``:

    experiments/pusht_methods.yaml     Finding 2/3: method comparison on PushT
    experiments/pusht_intrinsic.yaml   Finding 4:   intrinsic reward comparison (Method 2)

Example:
    python scripts/run_experiments.py experiments/pusht_methods.yaml
    python scripts/run_experiments.py experiments/pusht_intrinsic.yaml --variants rnd collision --seeds 0 1 2
    python scripts/analyze_results.py runs/experiments/pusht_methods/results.csv
"""
import argparse
import os
import traceback

import yaml

from oewm.experiment import has_result, read_results, run_variant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--variants", nargs="*", default=None, help="subset of variants to run")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="override seeds")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--rerun", action="store_true", help="run even if a results row exists")
    args = ap.parse_args()

    with open(args.experiment) as f:
        exp = yaml.safe_load(f)
    exp.setdefault("name", os.path.splitext(os.path.basename(args.experiment))[0])
    results_path = os.path.join(exp["run_root"], "results.csv")
    seeds = args.seeds if args.seeds is not None else exp.get("seeds", [0, 1, 2])
    variants = {k: v for k, v in exp["variants"].items() if args.variants is None or k in args.variants}

    for variant, spec in variants.items():
        for seed in seeds:
            if not args.rerun and has_result(read_results(results_path), variant, seed):
                print(f"[skip] {variant} seed={seed} (already in {results_path})")
                continue
            print(f"\n===== {exp['name']}: {variant} seed={seed} =====")
            try:
                row = run_variant(exp, variant, spec or {}, seed, results_path, args.device)
                print(f"[done] {variant} seed={seed}: success={row['success_rate']:.3f} "
                      f"coverage={row.get('contact_coverage', float('nan')):.3f}")
            except Exception:
                traceback.print_exc()
                print(f"[fail] {variant} seed={seed}; see {os.path.join(exp['run_root'], variant, f'seed{seed}', 'run.log')}")
    print(f"\nresults: {results_path}")


if __name__ == "__main__":
    main()
