from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import (accuracy_per_1k_tokens, exact_match,
                         retrieval_exact_match, token_efficiency_ratio,
                         gold_line_coverage)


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


# -- gold line coverage (D-009) -----------------------------------------
GOLD = "def f(x):\n    y = x + 1\n    return y\n"


def test_coverage_full_when_gold_split_across_chunks():
    """The case retrieval EM cannot score: the gold is split into two chunks."""
    assert gold_line_coverage(["def f(x):\n    y = x + 1", "return y"], GOLD) == 1.0
    assert retrieval_exact_match(["# a.py\ndef f(x):\n    y = x + 1", "# a.py\nreturn y"], GOLD) == 0


def test_coverage_partial():
    assert gold_line_coverage(["def f(x):"], GOLD) == 1 / 3


def test_coverage_whitespace_insensitive():
    assert gold_line_coverage(["def f( x ):\n  y=x+1\nreturn  y"], GOLD) == 1.0


def test_coverage_overlap_cannot_inflate():
    """Chunk overlap repeats lines; a line counts at most as often as in the gold."""
    assert gold_line_coverage(["return y", "return y", "return y"], GOLD) == 1 / 3


def test_coverage_empty():
    assert gold_line_coverage([], GOLD) == 0.0
    assert gold_line_coverage(["anything"], "") == 0.0


# -- D-014: snippet paths ------------------------------------------------
def test_context_paths_align_with_snippets():
    from src.data import context_paths, context_snippets
    row = {"context": [{"snippet": "a", "path": "x/a.py"}, {"snippet": "b"}]}
    assert context_paths(row) == ["x/a.py", ""]
    assert len(context_paths(row)) == len(context_snippets(row))


# -- D-017 ----------------------------------------------------------------
def test_repobench_es_is_indel_ratio():
    from src.metrics import edit_similarity_repobench
    assert edit_similarity_repobench("abc", "abc") == 1.0
    # indel: "abc" vs "abd" -> 1 - 2/6
    assert abs(edit_similarity_repobench("abc", "abd") - (1 - 2 / 6)) < 1e-9


def test_validity_restores_first_line_indent():
    from src.chunkers.base import Chunk
    from src.chunkstats import syntactic_validity
    body = Chunk(text="x = 1\n        y = 2\n        return y", file_path="f.py")
    method = Chunk(text="def f(self):\n        return 1", file_path="f.py")
    cut = Chunk(text="def f(self):\n    return (1,", file_path="f.py")
    assert syntactic_validity([body, method])["n_valid"] == 2
    assert syntactic_validity([cut])["n_valid"] == 0
