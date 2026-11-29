#!/usr/bin/env python
"""Finding 8, analysis 3: controlled dataset comparisons.

Builds offline training subsets with independently varied size and contact coverage from
a pool of collected trajectories, then trains + evaluates a world model on each subset for
every seed. Results go to ``<run_root>/results.csv`` (same schema as run_experiments.py)
and are analysed with ``scripts/analyze_results.py --finding8``.

Example:
    python scripts/coverage_study.py experiments/pusht_coverage.yaml
"""
import argparse
import glob
import json
import os
import traceback

import yaml

from oewm.analysis.subsets import build_subset, load_segments, write_subset
from oewm.experiment import has_result, read_results, run_variant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--build-only", action="store_true", help="only build the subsets")
    args = ap.parse_args()

    with open(args.experiment) as f:
        exp = yaml.safe_load(f)
    exp.setdefault("name", os.path.splitext(os.path.basename(args.experiment))[0])
    st = exp["subsets"]
    pool = sorted({d for pattern in st["source_data"] for d in glob.glob(pattern) if os.path.isdir(d)})
    if not pool:
        raise FileNotFoundError(f"no source data dirs match {st['source_data']}")
    print(f"building segments (len {st['segment_len']}) from {len(pool)} data dirs ...")
    segments = load_segments(pool, st["segment_len"])
    print(f"{len(segments)} segments available")

    subset_root = os.path.join(exp["run_root"], "subsets")
    built = {}
    pairs = st.get("pairs") or [(n, c) for n in st["sizes"] for c in st["coverages"]]
    for n, cov in pairs:
        n = int(n)
        name = f"n{n}_cov{int(round(cov * 100)):02d}"
        out = os.path.join(subset_root, name)
        if os.path.exists(os.path.join(out, "subset.json")):
            with open(os.path.join(out, "subset.json")) as f:
                info = json.load(f)
        else:
            chosen = build_subset(segments, n, cov, seed=st.get("seed", 0))
            info = write_subset(chosen, out, {"target_transitions": n, "target_coverage": cov})
        print(f"{name}: {info['transitions']} transitions, coverage {info['contact_coverage']:.3f}")
        if abs(info["contact_coverage"] - cov) > st.get("coverage_tolerance", 0.05):
            print(f"   warning: achieved coverage differs from target by > tolerance; pool may lack contacts")
        built[name] = out
    if args.build_only:
        return

    results_path = os.path.join(exp["run_root"], "results.csv")
    for seed in (args.seeds if args.seeds is not None else exp.get("seeds", [0, 1, 2])):
        for name, path in built.items():
            if has_result(read_results(results_path), name, seed):
                print(f"[skip] {name} seed={seed}")
                continue
            try:
                run_variant(exp, name, {"pipeline": "train_only", "data": [path]}, seed, results_path, args.device)
            except Exception:
                traceback.print_exc()
    print(f"results: {results_path}")


if __name__ == "__main__":
    main()
