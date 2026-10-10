"""Tests for the hand-written chunking logic.

The merge and split paths are where bugs hide: they are the parts not supplied
by a library. Run with: python -m pytest tests/ -v
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunkers.base import Chunk
from src.config import load_config


class WordCounter:
    """Stand-in tokenizer: 1 token per whitespace-separated word."""

    def count(self, text: str) -> int:
        return len(text.split())


def make_ast_chunker(max_tokens=50, min_tokens=10):
    """Build an ASTChunker without triggering tree-sitter import at class level."""
    from src.chunkers.ast_chunker import ASTChunker

    chunker = ASTChunker.__new__(ASTChunker)      # bypass parser construction
    chunker.counter = WordCounter()
    chunker.breadcrumbs = True
    chunker.max_chunk_tokens = max_tokens
    chunker.min_chunk_tokens = min_tokens
    chunker.target_nodes = {"function_definition", "class_definition"}
    chunker.recurse_on_oversize = True
    chunker.parse_failures = 0
    return chunker


def _chunk(text, node_type="function_definition"):
    return Chunk(text=text, file_path="f.py", node_type=node_type,
                 meta={"breadcrumb": "f.py"})


# -- merge --------------------------------------------------------------
def test_small_siblings_are_merged():
    c = make_ast_chunker(max_tokens=50, min_tokens=10)
    units = [_chunk("a b c"), _chunk("d e f"), _chunk("g h i")]   # 3 tokens each
    out = c._merge_small(units, "f.py")
    assert len(out) == 1, "three tiny siblings should merge into one chunk"
    assert out[0].node_type == "merged"
    assert out[0].meta["merged_from"] == ["function_definition"] * 3


def test_large_nodes_are_not_merged():
    c = make_ast_chunker(max_tokens=50, min_tokens=10)
    big = " ".join(["x"] * 30)
    units = [_chunk(big), _chunk(big)]
    out = c._merge_small(units, "f.py")
    assert len(out) == 2, "nodes above min_chunk_tokens must stay separate"


def test_merge_respects_max_budget():
    c = make_ast_chunker(max_tokens=20, min_tokens=10)
    units = [_chunk(" ".join(["x"] * 8)) for _ in range(6)]   # 8 tokens each, all small
    out = c._merge_small(units, "f.py")
    for chunk in out:
        assert WordCounter().count(chunk.text) <= 20, "merge must not exceed the budget"
    assert len(out) == 3, "48 tokens of 8-token units at budget 20 -> 3 chunks"


def test_merge_preserves_order_and_content():
    c = make_ast_chunker(max_tokens=100, min_tokens=10)
    units = [_chunk("one"), _chunk("two"), _chunk("three")]
    out = c._merge_small(units, "f.py")
    assert out[0].text.split("\n") == ["one", "two", "three"]


def test_mixed_sizes_flush_correctly():
    c = make_ast_chunker(max_tokens=50, min_tokens=10)
    big = " ".join(["x"] * 30)
    units = [_chunk("a"), _chunk("b"), _chunk(big), _chunk("c")]
    out = c._merge_small(units, "f.py")
    assert len(out) == 3                      # [a+b], [big], [c]
    assert out[0].node_type == "merged"
    assert out[1].text == big
    assert out[2].text == "c"


def test_empty_input():
    c = make_ast_chunker()
    assert c._merge_small([], "f.py") == []


# -- fallback line splitting --------------------------------------------
def test_fallback_respects_budget_and_keeps_all_content():
    c = make_ast_chunker(max_tokens=10, min_tokens=3)
    source = "\n".join(f"line {i} with some words here" for i in range(20))
    out = c._fallback(source, "f.py")
    assert out, "fallback must still produce chunks"
    assert all(ch.node_type == "unparsed" for ch in out)
    rebuilt = "".join(ch.text for ch in out)
    assert rebuilt.strip() == source.strip(), "fallback must not lose source content"
    assert c.parse_failures == 1


# -- config -------------------------------------------------------------
def test_pipeline_configs_share_the_same_token_budget():
    """The fairness anchor: neither pipeline may use a larger chunk budget."""
    a = load_config("pipeline_a")
    b = load_config("pipeline_b")
    assert a["chunker"]["chunk_size_tokens"] == b["chunker"]["max_chunk_tokens"]
    assert a["chunking"]["breadcrumbs"] == b["chunking"]["breadcrumbs"]
    assert a["embedding"] == b["embedding"]
    assert a["generation"] == b["generation"]
    assert a["retrieval"]["k_values"] == b["retrieval"]["k_values"]
