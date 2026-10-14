"""Tests for the paired statistics, including the scipy-free binomial path."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from src.stats import (_exact_binom_two_sided, bootstrap_ci, holm, mcnemar, noninferiority,
                       paired_bootstrap)


# -- exact binomial, checkable by hand ----------------------------------
def test_binom_all_one_sided():
    # 10 of 10 discordant pairs favour B: 2 * (1/2)^10
    assert abs(_exact_binom_two_sided(10, 10) - 2 * 0.5 ** 10) < 1e-12


def test_binom_known_value():
    # 3 of 10: 2 * (1+10+45+120)/1024
    assert abs(_exact_binom_two_sided(3, 10) - 2 * 176 / 1024) < 1e-12


def test_binom_even_split_is_one():
    assert _exact_binom_two_sided(5, 10) == 1.0


def test_binom_zero_pairs():
    assert _exact_binom_two_sided(0, 0) == 1.0


# -- McNemar ------------------------------------------------------------
def test_mcnemar_counts_discordant_pairs_only():
    a = [1, 1, 0, 0, 1, 1]
    b = [1, 0, 1, 1, 1, 1]          # concordant: 1,5,6 | A-only: 2 | B-only: 3,4
    r = mcnemar(a, b)
    assert r["a_only"] == 1 and r["b_only"] == 2 and r["n_discordant"] == 3


def test_mcnemar_identical_is_not_significant():
    r = mcnemar([1, 0, 1, 0], [1, 0, 1, 0])
    assert r["n_discordant"] == 0 and r["p_value"] == 1.0


def test_mcnemar_strong_effect_is_significant():
    a = [0] * 12
    b = [1] * 12
    assert mcnemar(a, b)["p_value"] < 0.001


# -- bootstrap ----------------------------------------------------------
def test_paired_bootstrap_detects_a_shift():
    """B is reliably better by ~0.2, with per-instance spread. CI must exclude 0."""
    import random
    rng = random.Random(0)
    a = [rng.uniform(0.3, 0.7) for _ in range(200)]
    b = [x + 0.2 + rng.uniform(-0.05, 0.05) for x in a]
    r = paired_bootstrap(a, b, n_resamples=1000)
    assert 0.15 < r["mean_diff"] < 0.25
    assert r["ci_low"] > 0, "a real shift must give a CI that excludes zero"
    assert r["ci_low"] < r["mean_diff"] < r["ci_high"]


def test_paired_bootstrap_finds_nothing_when_there_is_nothing():
    """No real difference: the CI must straddle zero, or the thesis reports noise."""
    import random
    rng = random.Random(1)
    a = [rng.uniform(0, 1) for _ in range(200)]
    b = [rng.uniform(0, 1) for _ in range(200)]
    r = paired_bootstrap(a, b, n_resamples=1000)
    assert r["ci_low"] < 0 < r["ci_high"]
    assert r["p_value"] > 0.05


def test_paired_bootstrap_is_deterministic():
    a, b = [0.1, 0.4, 0.3, 0.9], [0.2, 0.5, 0.2, 0.8]
    assert paired_bootstrap(a, b, n_resamples=300) == paired_bootstrap(a, b, n_resamples=300)


def test_bootstrap_ci_brackets_the_mean():
    r = bootstrap_ci([0.2, 0.4, 0.6, 0.8], n_resamples=500)
    assert r["ci_low"] <= r["mean"] <= r["ci_high"]


# -- Holm (D-012) --------------------------------------------------------
def test_holm_known_values():
    # sorted 0.01, 0.02, 0.04 -> 0.03, 0.04, 0.04 (monotone), back in input order
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_holm_caps_at_one_and_handles_empty():
    assert holm([0.5, 0.9]) == [1.0, 1.0]
    assert holm([]) == []


# -- RQ3 non-inferiority (D-017) -------------------------------------------
def test_noninferiority_passes_when_b_is_close_to_a():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.2, 0.6, 2000)
    b = a - 0.005 + rng.normal(0, 0.1, 2000)          # B 0.005 lower, well inside 0.02
    r = noninferiority(a.tolist(), b.tolist(), margin=0.02, n_resamples=2000)
    assert r["ci_low"] > -0.02 and r["p_value"] < 0.025


def test_noninferiority_fails_when_b_is_beyond_the_margin():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.2, 0.6, 2000)
    b = a - 0.04 + rng.normal(0, 0.1, 2000)           # B 0.04 lower, outside 0.02
    r = noninferiority(a.tolist(), b.tolist(), margin=0.02, n_resamples=2000)
    assert r["ci_low"] < -0.02 and r["p_value"] > 0.5
