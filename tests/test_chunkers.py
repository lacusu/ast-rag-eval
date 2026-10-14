"""Tests for the hand-written chunking logic.

The merge and split paths are where bugs hide: they are the parts not supplied
by a library. Run with: python -m pytest tests/ -v
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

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


class CharCounter:
    """Counts characters, so the newline that joins merged units costs a token."""

    def count(self, text: str) -> int:
        return len(text)


def test_merge_counts_the_joining_newlines():
    """Summing unit sizes let merged chunks exceed the budget (D-010)."""
    c = make_ast_chunker(max_tokens=10, min_tokens=8)
    c.counter = CharCounter()
    units = [_chunk("aaaaa", "expression_statement"), _chunk("bbbbb", "expression_statement")]
    for m in c._merge_small(units, "f.py"):
        assert len(m.text) <= 10, repr(m.text)


def test_single_line_over_budget_is_cut_by_tokens():
    """An embedded blob on one line must not become one giant chunk (D-010)."""
    from types import SimpleNamespace

    c = make_ast_chunker(max_tokens=10, min_tokens=3)
    line = " ".join(f"w{i}" for i in range(95)) + "\n"
    node = SimpleNamespace(type="string_content", start_byte=0)
    out = c._split_lines(node, line, "f.py", "f.py")
    assert all(c.counter.count(ch.text) <= 10 for ch in out)
    assert "".join(ch.text for ch in out) == line, "cutting must not lose content"


# -- oversized definitions keep their header (D-008) --------------------
# These use the real tree-sitter parser: the bug lived in how the syntax tree
# is walked, which the parser-free tests above cannot see.
BIG_SOURCE = '''
class Big(Base):
    """A class far larger than the budget."""

    def small(self):
        return 1

    @property
    def large(self):
        """Large method."""
        a = alpha + beta + gamma + delta + epsilon
        b = alpha + beta + gamma + delta + epsilon
        if a > b:
            c = alpha + beta + gamma + delta + epsilon
            d = alpha + beta + gamma + delta + epsilon
        else:
            c = alpha - beta - gamma - delta - epsilon
        return a + b + c
'''


_REAL_CHUNKER = """
import json, sys
sys.path.insert(0, sys.argv[1])
from src.chunkers.ast_chunker import ASTChunker

class WordCounter:
    def count(self, text):
        return len(text.split())

chunker = ASTChunker(WordCounter(), max_chunk_tokens=40, min_chunk_tokens=5)
print(json.dumps([
    {"text": c.text, "node_type": c.node_type, "breadcrumb": c.meta.get("breadcrumb", "")}
    for c in chunker.chunk(sys.stdin.read(), file_path="big.py")
]))
"""


@pytest.fixture(scope="module")
def real_chunks():
    """Chunk BIG_SOURCE with the REAL tree-sitter parser, in a fresh interpreter.

    tests/test_generate.py installs the e2e fakes into sys.modules at collection
    time, and the fake tree-sitter (built on Python's ast) has a different tree
    shape - it is why this bug survived the dry run. The real parser therefore
    cannot be loaded in this process.
    """
    root = str(Path(__file__).resolve().parent.parent)
    res = subprocess.run([sys.executable, "-c", _REAL_CHUNKER, root], input=BIG_SOURCE,
                         capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_oversized_class_keeps_its_header(real_chunks):
    assert real_chunks[0]["text"].lstrip().startswith("class Big(Base):"), real_chunks[0]


def test_oversized_decorated_method_keeps_decorator_and_def(real_chunks):
    owner = next(c["text"] for c in real_chunks if "def large(self):" in c["text"])
    assert "@property" in owner
    assert owner.index("@property") < owner.index("def large(self):")


def test_split_produces_no_bare_header_fragments(real_chunks):
    for c in real_chunks:
        assert c["node_type"] not in {"identifier", "parameters", "argument_list", "decorator"}, c
        assert c["text"].strip() not in {"Big", "large", "(self)", "(Base)"}


def test_split_loses_no_source_content(real_chunks):
    rebuilt = "".join("".join(c["text"] for c in real_chunks).split())
    assert rebuilt == "".join(BIG_SOURCE.split())


def test_breadcrumb_names_decorated_definitions(real_chunks):
    trails = [c["breadcrumb"] for c in real_chunks]
    assert any("large" in t for t in trails)
    assert not any("decorated_definition" in t for t in trails)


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
    assert a["retrieval"]["budgets"] == b["retrieval"]["budgets"]      # D-011
    assert a["tokenizer"] == b["tokenizer"]
    assert a["dataset"] == b["dataset"]
