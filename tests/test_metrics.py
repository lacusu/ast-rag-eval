from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import (accuracy_per_1k_tokens, exact_match,
                         retrieval_exact_match, token_efficiency_ratio)


def test_retrieval_em_whitespace_insensitive():
    assert retrieval_exact_match(["def   foo( ):\n    pass"], "def foo(): pass") == 1


def test_retrieval_em_missing():
    assert retrieval_exact_match(["def bar(): pass"], "def foo(): pass") == 0


def test_retrieval_em_empty_gold():
    assert retrieval_exact_match(["anything"], "") == 0


def test_exact_match_normalises():
    assert exact_match("x =  1", "x = 1") == 1


def test_ter_and_inverse_are_consistent():
    ter = token_efficiency_ratio(2000.0, 0.5)
    inv = accuracy_per_1k_tokens(2000.0, 0.5)
    assert ter == 4000.0
    assert abs(inv - 0.25) < 1e-9


def test_ter_guards_zero_accuracy():
    assert token_efficiency_ratio(1000.0, 0.0) == float("inf")


def test_retrieval_em_ignores_signature_spacing():
    """def foo( ) and def foo() must compare equal for a containment check."""
    assert retrieval_exact_match(["class A:\n    def foo( self ):\n        pass"],
                                 "def foo(self): pass") == 1


def test_retrieval_em_across_multiple_snippets():
    assert retrieval_exact_match(["irrelevant", "def target(): return 1"],
                                 "def target(): return 1") == 1
