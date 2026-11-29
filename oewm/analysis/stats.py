"""Statistics for the reporting protocol and Finding 8 (numpy only, no scipy).

* :func:`summarize` - mean ± std (and n) across seeds.
* :func:`pearson` - Pearson r with a bootstrap CI and a permutation p-value.
* :func:`ols` - linear regression with standardised coefficients and bootstrap CIs, used to
  test whether contact coverage stays predictive of success after controlling for dataset
  size (log transitions) and collection method (one-hot).
* :func:`tost_equivalence` - two one-sided tests via bootstrap: are two groups' mean success
  within ±margin percentage points?
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


def summarize(values: Sequence[float]) -> Dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    return {"mean": float(v.mean()) if len(v) else float("nan"),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "n": int(len(v))}


def pearson(x: Sequence[float], y: Sequence[float], n_boot: int = 5000, n_perm: int = 5000,
            seed: int = 0) -> Dict[str, float]:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return {"r": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_perm": float("nan"), "n": len(x)}
    rng = np.random.default_rng(seed)
    r = float(np.corrcoef(x, y)[0, 1])
    boots = []
    for _ in range(n_boot):
        i = rng.integers(len(x), size=len(x))
        if x[i].std() > 0 and y[i].std() > 0:
            boots.append(np.corrcoef(x[i], y[i])[0, 1])
    perm = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(n_perm)])
    p = float((np.sum(np.abs(perm) >= abs(r)) + 1) / (n_perm + 1))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return {"r": r, "ci_low": float(lo), "ci_high": float(hi), "p_perm": p, "n": int(len(x))}


def _design(columns: Dict[str, np.ndarray]) -> tuple:
    names = list(columns)
    X = np.column_stack([columns[n] for n in names]).astype(np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return names, (X - mu) / sd


def ols(y: Sequence[float], predictors: Dict[str, Sequence[float]], n_boot: int = 2000,
        seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Standardised OLS: y ~ 1 + predictors. Returns beta and 95% bootstrap CI per predictor."""
    y = np.asarray(y, np.float64)
    names, Xs = _design({k: np.asarray(v, np.float64) for k, v in predictors.items()})
    ys = (y - y.mean()) / (y.std() or 1.0)
    A = np.column_stack([np.ones(len(ys)), Xs])
    coef = np.linalg.lstsq(A, ys, rcond=None)[0]
    beta = coef[1:]
    resid = ys - A @ coef
    ss_tot = float(((ys - ys.mean()) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(len(ys), size=len(ys))
        boots.append(np.linalg.lstsq(A[i], ys[i], rcond=None)[0][1:])
    boots = np.asarray(boots)
    out = {n: {"beta": float(beta[j]), "ci_low": float(np.percentile(boots[:, j], 2.5)),
               "ci_high": float(np.percentile(boots[:, j], 97.5))} for j, n in enumerate(names)}
    out["_model"] = {"r2": r2, "n": int(len(ys))}
    return out


def one_hot(labels: Sequence[str], drop_first: bool = True) -> Dict[str, np.ndarray]:
    cats = sorted(set(labels))
    cats = cats[1:] if drop_first else cats
    return {f"method={c}": np.array([l == c for l in labels], dtype=np.float64) for c in cats}


def tost_equivalence(a: Sequence[float], b: Sequence[float], margin: float = 5.0, alpha: float = 0.05,
                     n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    """Equivalent if the (1 - 2*alpha) bootstrap CI of mean(a) - mean(b) lies inside ±margin."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    diffs = np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(diffs, [100 * alpha, 100 * (1 - alpha)])
    return {"diff": float(a.mean() - b.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "margin": margin, "equivalent": bool(lo > -margin and hi < margin)}


def group_by(rows: List[dict], keys: Sequence[str]) -> Dict[tuple, List[dict]]:
    out: Dict[tuple, List[dict]] = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return out


def aggregate(rows: List[dict], keys: Sequence[str], metrics: Sequence[str]) -> List[dict]:
    """Mean ± std of ``metrics`` for every group of ``keys`` (e.g. method across seeds)."""
    table = []
    for k, grp in group_by(rows, keys).items():
        row = dict(zip(keys, k))
        row["n_seeds"] = len({g.get("seed") for g in grp})
        for m in metrics:
            vals = [float(g[m]) for g in grp if g.get(m) not in (None, "")]
            s = summarize(vals)
            row[f"{m}_mean"], row[f"{m}_std"] = s["mean"], s["std"]
        table.append(row)
    return table


def as_float(rows: List[dict], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows], dtype=np.float64)


def maybe(x: Optional[float]) -> str:
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
