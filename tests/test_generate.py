"""Tests for the generation backends, especially the decode-time early stop."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.e2e.fakes import install_all

install_all()

from src.config import load_config          # noqa: E402
from src.generate import (MLXGenerator, StubGenerator,  # noqa: E402
                          _first_code_line, build_generator, build_prompt)


def _cfg(**over):
    cfg = load_config()
    cfg["generation"].update(over)
    return cfg


# -- the early stop -----------------------------------------------------
def test_streaming_stops_at_first_newline():
    """The scripted stream holds 9 pieces and 3 newlines; we must stop at the first."""
    gen = MLXGenerator(_cfg(backend="mlx", stop_at_newline=True))
    gen.model.pieces_consumed = 0
    out = gen.generate("def process_payment(self, payload")
    assert out == "    result = service.process_payment(payload)"
    assert gen.model.pieces_consumed == 4, (
        f"expected to stop after 4 pieces, consumed {gen.model.pieces_consumed} "
        "- the early stop is not firing, and the sweep will cost ~3x more"
    )


def test_whole_generation_consumes_everything_when_stop_disabled():
    gen = MLXGenerator(_cfg(backend="mlx", stop_at_newline=False))
    gen.model.pieces_consumed = 0
    gen.generate("def process_invoice(self, payload")
    assert gen.model.pieces_consumed == 9


def test_streaming_stops_at_chat_end_marker():
    """D-013: <|im_end|> is not the config's EOS, so we must stop on it ourselves."""
    gen = MLXGenerator(_cfg(backend="mlx", stop_at_newline=True))
    consumed = []

    def stream(model, tokenizer, prompt=None, **kw):
        for piece in ["x = f(a)", "<|im_", "end|>", "y = 2", "\n", "z"]:
            consumed.append(piece)
            yield piece
    gen._stream = stream
    assert gen.generate("anything") == "x = f(a)"
    assert len(consumed) == 3


def test_end_marker_is_cut_from_output():
    assert _first_code_line("x = 1<|im_end|>") == "x = 1"
    assert _first_code_line("x = 1<|endoftext|>junk\ny") == "x = 1"
    assert _first_code_line("<|im_end|>") == ""


def test_output_is_always_a_single_line():
    gen = MLXGenerator(_cfg(backend="mlx", stop_at_newline=False))
    assert "\n" not in gen.generate("def process_ledger(self, payload")


# -- output normalisation ----------------------------------------------
def test_strips_markdown_fences():
    assert _first_code_line("```python\nx = 1\n```") == "x = 1"


def test_skips_leading_blank_lines():
    assert _first_code_line("\n\n  y = 2\nz = 3") == "  y = 2"


def test_empty_output():
    assert _first_code_line("") == ""
    assert _first_code_line("\n\n") == ""


# -- factory and prompt -------------------------------------------------
def test_backend_factory():
    assert isinstance(build_generator(_cfg(backend="stub")), StubGenerator)
    assert isinstance(build_generator(_cfg(backend="mlx")), MLXGenerator)
    try:
        build_generator(_cfg(backend="nonsense"))
        raise AssertionError("should reject an unknown backend")
    except ValueError:
        pass


def test_prompt_shows_current_file_path_and_imports():
    """D-014: the file being edited is shown as RepoBench presents it."""
    p = build_prompt([], "x = helper()\n", file_path="pkg/mod.py",
                     imports="from pkg.util import helper")
    assert "# Path: pkg/mod.py\nfrom pkg.util import helper\nx = helper()" in p
    # Both are optional; without them the prompt is the bare prefix.
    assert "# Path:" not in build_prompt([], "x = 1\n")


def test_prompt_contains_context_and_prefix():
    from src.chunkers.base import Chunk
    c = Chunk(text="def helper(): pass", file_path="u.py", meta={"breadcrumb": "u.py"})
    p = build_prompt([c], "import os\n", breadcrumbs=True)
    assert "def helper(): pass" in p and "import os" in p and "u.py" in p
