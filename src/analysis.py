"""Loading results and pairing them for the paired tests.

Every p-value in the thesis is computed on two frames that this module aligned
on `instance_id`. A pairing error (wrong budget, wrong pipeline, wrong side of
the subtraction, an unmatched instance) would not raise; it would just report a
different comparison. So the pairing lives here, behind tests, and
scripts/04_analyze.py only formats what it is given.

Convention for every pair: (label, a, b), with the reported difference b - a.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SHORT = {"pipeline_a": "A", "pipeline_b": "B"}


def load(results_dir: Path | str = "results") -> pd.DataFrame:
    """Every record in results_dir/pipeline_*.jsonl, one row per key.

    Where a full and a retrieval-only record share a key, the full record wins.
    A torn line from a hard kill is skipped.
    """
    rows = []
    for path in sorted(Path(results_dir).glob("pipeline_*.jsonl")):
        with path.open() as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if not rows:
        raise SystemExit("no results found - run scripts/03_run_benchmark.py first")
    df = pd.DataFrame(rows)
    if "mode" not in df:
        df["mode"] = "full"
    df["mode"] = df["mode"].fillna("full")
    # "full" sorts before "retrieval-only", so the full record wins a duplicate key
    df = df.sort_values("mode").drop_duplicates(subset="key", keep="first")
    return df


def align(df: pd.DataFrame, a_mask, b_mask) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows selected by each mask, restricted to instances present in both,
    indexed by instance_id and in the same order."""
    a = df[a_mask].set_index("instance_id")
    b = df[b_mask].set_index("instance_id")
    common = a.index.intersection(b.index)
    return a.loc[common], b.loc[common]


def paired_at(df: pd.DataFrame, value, column: str, by: str = "k"):
    """A against B at the same k (or budget), on instances where both have `column`."""
    sub = df[(df[by] == value)].dropna(subset=[column])
    return align(sub, sub.pipeline == "pipeline_a", sub.pipeline == "pipeline_b")


def matched_budget_pairs(bdf: pd.DataFrame) -> list[tuple]:
    """D-011, the primary comparison: A at budget T against B at the same T."""
    is_a, is_b = bdf.pipeline == "pipeline_a", bdf.pipeline == "pipeline_b"
    return [(f"T={t}", *align(bdf, is_a & (bdf.budget == t), is_b & (bdf.budget == t)))
            for t in sorted(bdf.budget.unique())]


def reduced_budget_pairs(bdf: pd.DataFrame, full: str = "pipeline_a",
                         reduced: str = "pipeline_b") -> list[tuple]:
    """RQ3: `reduced` at budget T against `full` at 2T, for every T whose 2T was run.

    a is full@2T, b is reduced@T, so the difference is reduced@T - full@2T.
    With full == reduced this is the within-pipeline control (D-018).
    """
    budgets = sorted(bdf.budget.unique())
    is_full, is_reduced = bdf.pipeline == full, bdf.pipeline == reduced
    return [(f"{SHORT[reduced]}@{t} vs {SHORT[full]}@{2 * t}",
             *align(bdf, is_full & (bdf.budget == 2 * t), is_reduced & (bdf.budget == t)))
            for t in budgets if 2 * t in budgets]
