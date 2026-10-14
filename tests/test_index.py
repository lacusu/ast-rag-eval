"""The matched-token-budget rule (D-011)."""
from src.index import select_within_budget


def test_takes_ranked_prefix_that_fits():
    assert select_within_budget([300, 400, 200], 1000) == 3
    assert select_within_budget([300, 400, 200], 700) == 2


def test_budget_is_inclusive():
    assert select_within_budget([500, 500], 1000) == 2


def test_stops_at_first_overflow_without_skipping():
    # 600 overflows a 1000 budget after 500; the 100 after it is NOT taken,
    # so the context is always a prefix of the ranking.
    assert select_within_budget([500, 600, 100], 1000) == 1


def test_top_chunk_over_budget_gives_empty_context():
    assert select_within_budget([510, 10], 500) == 0


def test_empty_ranking():
    assert select_within_budget([], 1000) == 0
