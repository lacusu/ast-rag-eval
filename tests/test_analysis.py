"""Tests for result loading and pairing - the frames every paired test runs on.

Each row carries a `tag` naming its own pipeline and budget, so a test can
check that a pair holds exactly the cells it claims to.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from src.analysis import align, load, matched_budget_pairs, paired_at, reduced_budget_pairs

BUDGETS = (500, 1000, 2000, 4000)


def _budget_frame(instances=("i0", "i1", "i2"), budgets=BUDGETS, drop=()):
    """One row per (pipeline, budget, instance), except the (pipeline, budget, instance) in `drop`."""
    rows = []
    for pipeline in ("pipeline_a", "pipeline_b"):
        for t in budgets:
            for iid in instances:
                if (pipeline, t, iid) in drop:
                    continue
                rows.append({"instance_id": iid, "pipeline": pipeline, "budget": t,
                             "tag": f"{pipeline}@{t}",
                             "score": t + (1 if pipeline == "pipeline_b" else 0)})
    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=0).reset_index(drop=True)   # order must not matter


# -- align ---------------------------------------------------------------
def test_align_keeps_only_instances_in_both_and_matches_order():
    df = _budget_frame(drop={("pipeline_a", 500, "i0"), ("pipeline_b", 500, "i2")})
    a, b = align(df, (df.pipeline == "pipeline_a") & (df.budget == 500),
                 (df.pipeline == "pipeline_b") & (df.budget == 500))
    assert list(a.index) == list(b.index) == ["i1"]


def test_align_rows_line_up_by_instance_despite_shuffled_input():
    df = _budget_frame(instances=[f"i{n}" for n in range(20)])
    a, b = align(df, (df.pipeline == "pipeline_a") & (df.budget == 1000),
                 (df.pipeline == "pipeline_b") & (df.budget == 1000))
    assert list(a.index) == list(b.index)
    assert len(a) == 20


# -- paired_at (k-sweep) -------------------------------------------------
def test_paired_at_drops_an_instance_missing_the_metric_on_either_side():
    df = pd.DataFrame([
        {"instance_id": "i0", "pipeline": "pipeline_a", "k": 5, "es": 0.5},
        {"instance_id": "i0", "pipeline": "pipeline_b", "k": 5, "es": 0.6},
        {"instance_id": "i1", "pipeline": "pipeline_a", "k": 5, "es": 0.5},
        {"instance_id": "i1", "pipeline": "pipeline_b", "k": 5, "es": np.nan},   # retrieval-only
        {"instance_id": "i0", "pipeline": "pipeline_a", "k": 10, "es": 0.9},
        {"instance_id": "i0", "pipeline": "pipeline_b", "k": 10, "es": 0.9},
    ])
    a, b = paired_at(df, 5, "es")
    assert list(a.index) == ["i0"]
    assert (a.pipeline == "pipeline_a").all() and (b.pipeline == "pipeline_b").all()
    assert (a.k == 5).all() and (b.k == 5).all()


# -- matched budget (D-011, primary) -------------------------------------
def test_matched_budget_pairs_never_cross_budgets_or_swap_pipelines():
    pairs = matched_budget_pairs(_budget_frame())
    assert [lab for lab, _, _ in pairs] == [f"T={t}" for t in BUDGETS]
    for lab, a, b in pairs:
        t = int(lab[2:])
        assert set(a.tag) == {f"pipeline_a@{t}"}
        assert set(b.tag) == {f"pipeline_b@{t}"}
        assert list(a.index) == list(b.index)


def test_matched_budget_pairs_diff_is_b_minus_a():
    for _, a, b in matched_budget_pairs(_budget_frame()):
        assert ((b.score - a.score) == 1).all()


# -- reduced budget (RQ3, D-017) -----------------------------------------
def test_reduced_budget_pairs_b_at_t_against_a_at_2t():
    pairs = reduced_budget_pairs(_budget_frame())
    assert [lab for lab, _, _ in pairs] == ["B@500 vs A@1000", "B@1000 vs A@2000", "B@2000 vs A@4000"]
    for lab, a, b in pairs:
        t = int(lab.split()[0][2:])
        assert set(a.tag) == {f"pipeline_a@{2 * t}"}      # a is the full budget...
        assert set(b.tag) == {f"pipeline_b@{t}"}          # ...so b - a is B@T - A@2T
        assert ((b.score - a.score) == (t + 1) - 2 * t).all()


def test_reduced_budget_pairs_skip_t_whose_2t_was_not_run():
    pairs = reduced_budget_pairs(_budget_frame(budgets=(1000, 2000, 3000)))
    assert [lab for lab, _, _ in pairs] == ["B@1000 vs A@2000"]


def test_reduced_budget_pairs_only_instances_present_at_both_budgets():
    df = _budget_frame(drop={("pipeline_a", 2000, "i1")})
    (lab, a, b), = [p for p in reduced_budget_pairs(df) if p[0] == "B@1000 vs A@2000"]
    assert list(a.index) == list(b.index) and "i1" not in a.index


@pytest.mark.parametrize("pipeline,name", [("pipeline_a", "A"), ("pipeline_b", "B")])
def test_within_pipeline_control_stays_in_one_pipeline(pipeline, name):
    pairs = reduced_budget_pairs(_budget_frame(), full=pipeline, reduced=pipeline)
    assert pairs[0][0] == f"{name}@500 vs {name}@1000"
    for lab, a, b in pairs:
        t = int(lab.split()[0][2:])
        assert set(a.tag) == {f"{pipeline}@{2 * t}"}
        assert set(b.tag) == {f"{pipeline}@{t}"}


# -- load ----------------------------------------------------------------
def _write(path: Path, records, torn: str | None = None):
    with path.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
        if torn:
            fh.write(torn)


def test_load_full_record_wins_over_retrieval_only_for_the_same_key(tmp_path):
    _write(tmp_path / "pipeline_a.retrieval.jsonl",
           [{"key": "i0|pipeline_a|5", "mode": "retrieval-only", "retrieval_em": 0}])
    _write(tmp_path / "pipeline_a.jsonl",
           [{"key": "i0|pipeline_a|5", "mode": "full", "retrieval_em": 1, "edit_similarity": 0.7}])
    df = load(tmp_path)
    assert len(df) == 1
    assert df.iloc[0]["mode"] == "full" and df.iloc[0]["edit_similarity"] == 0.7


def test_load_skips_a_torn_final_line_and_defaults_missing_mode_to_full(tmp_path):
    _write(tmp_path / "pipeline_b.jsonl", [{"key": "i0|pipeline_b|5"}], torn='{"key": "i1|pipe')
    df = load(tmp_path)
    assert list(df.key) == ["i0|pipeline_b|5"]
    assert list(df["mode"]) == ["full"]


def test_load_ignores_files_that_are_not_pipeline_results(tmp_path):
    _write(tmp_path / "pipeline_a.jsonl", [{"key": "i0|pipeline_a|5"}])
    _write(tmp_path / "manifest.jsonl", [{"key": "not a result"}])
    assert list(load(tmp_path).key) == ["i0|pipeline_a|5"]


def test_load_with_no_results_exits(tmp_path):
    with pytest.raises(SystemExit):
        load(tmp_path)
