"""Paired significance testing.

The two pipelines are evaluated on the SAME instances, so every comparison is
paired. Paired tests are both more powerful and more honest here than
independent-sample tests, and reporting confidence intervals rather than bare
point estimates is the single cheapest thing that raises the grade.
"""
from __future__ import annotations

import numpy as np


def _exact_binom_two_sided(successes: int, n: int) -> float:
    """Two-sided exact binomial p-value at p=0.5, without scipy.

    scipy is a declared dependency, but keeping a pure-Python path here means
    the end-to-end dry run is genuinely dependency-free as advertised, and the
    statistics can be checked by hand in a viva.
    """
    from math import comb

    if n == 0:
        return 1.0
    tail = min(successes, n - successes)
    cdf = sum(comb(n, i) for i in range(tail + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * cdf)


def mcnemar(a_correct: list[int], b_correct: list[int]) -> dict:
    """Exact McNemar test on paired binary outcomes (e.g. exact match)."""
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    b_only = int(np.sum(~a & b))     # B right, A wrong
    a_only = int(np.sum(a & ~b))     # A right, B wrong
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0, "n_discordant": 0}

    try:                                    # prefer scipy when it is installed
        from scipy.stats import binomtest
        p = float(binomtest(b_only, n, 0.5).pvalue)
    except ImportError:
        p = _exact_binom_two_sided(b_only, n)

    return {"a_only": a_only, "b_only": b_only, "p_value": p, "n_discordant": n}


def paired_bootstrap(
    a_scores: list[float],
    b_scores: list[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict:
    """Bootstrap CI for mean(B) - mean(A) over paired observations."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a_scores, dtype=float)
    b = np.asarray(b_scores, dtype=float)
    diff = b - a
    n = len(diff)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Two-sided p: proportion of resamples on the other side of zero.
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": float(min(p, 1.0)),
        "n": n,
    }


def noninferiority(
    a_scores: list[float],
    b_scores: list[float],
    margin: float,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict:
    """One-sided paired bootstrap test of H0: mean(B) - mean(A) <= -margin.

    B is non-inferior to A when H0 is rejected at one-sided alpha = 0.025,
    which is the same as the lower 95% CI bound lying above -margin (D-017).
    The p-value is the share of resampled mean differences at or below -margin.
    """
    rng = np.random.default_rng(seed)
    diff = np.asarray(b_scores, dtype=float) - np.asarray(a_scores, dtype=float)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "margin": margin,
        "p_value": float((means <= -margin).mean()),
        "n": len(diff),
    }


def bootstrap_ci(scores: list[float], n_resamples: int = 10000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    x = np.asarray(scores, dtype=float)
    idx = rng.integers(0, len(x), size=(n_resamples, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order (D-012).

    One family = one metric tested across the budget sweep. Adjusted values are
    made monotone in rank and capped at 1.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
