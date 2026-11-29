#!/usr/bin/env python
"""Aggregate experiment results and run the Finding 8 statistics.

* Always: mean ± std across seeds for every variant (reporting protocol).
* ``--finding8``: Pearson r (coverage vs success, size vs success) with bootstrap CIs and
  permutation p-values; standardised OLS ``success ~ coverage + log(size) [+ method]``;
  and, for controlled subsets (``n<size>_cov<pct>``), TOST equivalence between subsets that
  share a coverage level but differ in size (margin in percentage points).

Writes ``summary.csv`` and ``report.md`` next to the first results file.

Example:
    python scripts/analyze_results.py runs/experiments/pusht_methods/results.csv
    python scripts/analyze_results.py runs/experiments/*/results.csv --finding8
"""
import argparse
import csv
import itertools
import json
import os
import re

import numpy as np

from oewm.analysis.stats import aggregate, ols, one_hot, pearson, tost_equivalence
from oewm.experiment import read_results

METRICS = ["success_rate", "mean_return", "transitions", "contact_coverage", "contact_diversity",
           "contact_to_free_ratio", "train_seconds"]


def fmt(mean, std, pct=False):
    if mean is None or np.isnan(mean):
        return "–"
    return f"{100 * mean:.1f} ± {100 * std:.1f}" if pct else f"{mean:.3g} ± {std:.2g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--finding8", action="store_true")
    ap.add_argument("--margin", type=float, default=5.0, help="equivalence margin in percentage points")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = [r for p in args.results for r in read_results(p)]
    rows = [r for r in rows if r.get("success_rate") not in (None, "") or r.get("mean_return") not in (None, "")]
    if not rows:
        raise SystemExit("no results rows found")
    out_dir = args.out or os.path.dirname(os.path.abspath(args.results[0]))
    os.makedirs(out_dir, exist_ok=True)

    table = aggregate(rows, ["experiment", "variant"], METRICS)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)

    md = ["# Results summary", "", "Mean ± std across seeds.", "",
          "| Experiment | Variant | Seeds | Success (%) | Return | Transitions | Contact coverage (%) | Contact/free error ratio |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for t in table:
        md.append(f"| {t['experiment']} | {t['variant']} | {t['n_seeds']} | "
                  f"{fmt(t['success_rate_mean'], t['success_rate_std'], True)} | "
                  f"{fmt(t['mean_return_mean'], t['mean_return_std'])} | "
                  f"{fmt(t['transitions_mean'], t['transitions_std'])} | "
                  f"{fmt(t['contact_coverage_mean'], t['contact_coverage_std'], True)} | "
                  f"{fmt(t['contact_to_free_ratio_mean'], t['contact_to_free_ratio_std'])} |")

    if args.finding8:
        ok = [r for r in rows if r.get("contact_coverage") not in (None, "") and r.get("transitions") not in (None, "")
              and r.get("success_rate") not in (None, "")]
        succ = np.array([float(r["success_rate"]) for r in ok])
        cov = np.array([float(r["contact_coverage"]) for r in ok])
        size = np.array([float(r["transitions"]) for r in ok])
        res = {
            "pearson_coverage_success": pearson(cov, succ),
            "pearson_size_success": pearson(size, succ),
        }
        preds = {"contact_coverage": cov, "log_transitions": np.log(np.maximum(size, 1))}
        methods = [r["variant"] if not re.match(r"n\d+_cov\d+", r["variant"]) else "subset" for r in ok]
        if len(set(methods)) > 1:
            preds.update(one_hot(methods))
        if len(ok) > len(preds) + 1:
            res["ols_success"] = ols(succ, preds)

        eq = []
        sub = [r for r in ok if re.match(r"n\d+_cov\d+", r["variant"])]
        by_cov = {}
        for r in sub:
            n, c = map(int, re.findall(r"\d+", r["variant"]))
            by_cov.setdefault(c, {}).setdefault(n, []).append(100 * float(r["success_rate"]))
        for c, sizes in sorted(by_cov.items()):
            for n1, n2 in itertools.combinations(sorted(sizes), 2):
                if len(sizes[n1]) > 1 and len(sizes[n2]) > 1:
                    eq.append({"coverage_pct": c, "size_a": n1, "size_b": n2,
                               **tost_equivalence(sizes[n1], sizes[n2], margin=args.margin)})
        res["equivalence_same_coverage"] = eq
        with open(os.path.join(out_dir, "finding8.json"), "w") as f:
            json.dump(res, f, indent=2)

        pc, ps = res["pearson_coverage_success"], res["pearson_size_success"]
        md += ["", "## Finding 8: coverage vs dataset size", "",
               "| Relationship | Pearson r | 95% bootstrap CI | permutation p | n |", "|---|---:|---:|---:|---:|",
               f"| Contact coverage vs success | {pc['r']:.3f} | [{pc['ci_low']:.3f}, {pc['ci_high']:.3f}] | {pc['p_perm']:.4f} | {pc['n']} |",
               f"| Dataset size vs success | {ps['r']:.3f} | [{ps['ci_low']:.3f}, {ps['ci_high']:.3f}] | {ps['p_perm']:.4f} | {ps['n']} |"]
        if "ols_success" in res:
            md += ["", "Standardised OLS: success ~ coverage + log(size) [+ method]", "",
                   "| Predictor | β | 95% bootstrap CI |", "|---|---:|---:|"]
            for k, v in res["ols_success"].items():
                if not k.startswith("_"):
                    md.append(f"| {k} | {v['beta']:.3f} | [{v['ci_low']:.3f}, {v['ci_high']:.3f}] |")
            md.append(f"\nR² = {res['ols_success']['_model']['r2']:.3f} (n = {res['ols_success']['_model']['n']})")
        if eq:
            md += ["", f"Equivalence (same coverage, different size; margin ±{args.margin:g} pts, 90% CI)", "",
                   "| Coverage | Size A | Size B | Δ success (pts) | 90% CI | Equivalent |", "|---:|---:|---:|---:|---:|---|"]
            for e in eq:
                md.append(f"| {e['coverage_pct']}% | {e['size_a']} | {e['size_b']} | {e['diff']:.1f} | "
                          f"[{e['ci_low']:.1f}, {e['ci_high']:.1f}] | {'yes' if e['equivalent'] else 'no'} |")

    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out_dir}/summary.csv and report.md")


if __name__ == "__main__":
    main()
