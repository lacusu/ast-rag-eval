"""Chunk-statistics table.

This is a real finding in its own right - it characterises how the two
strategies differ before any accuracy is measured - and it belongs in the
Results chapter regardless of how the accuracy comparison turns out.
"""
from __future__ import annotations

import ast as _pyast
from collections import Counter

import numpy as np


def _restore_first_line_indent(text: str) -> str:
    """Give line 1 back the indentation it had in the source file (D-017).

    A chunk starts at a node's first byte, so its first line has lost its
    leading whitespace while later lines keep theirs. `x = 1\n        y = 2` then
    fails with "unexpected indent" although the code is intact. When line 1 is
    unindented, does not open a block, and every later line is indented, line 1
    gets the later lines' common indentation. Applied to both pipelines alike.
    """
    lines = text.splitlines()
    if len(lines) < 2 or lines[0][:1].isspace() or lines[0].rstrip().endswith(":"):
        return text
    rest = [l for l in lines[1:] if l.strip()]
    if not rest:
        return text
    indent = min(len(l) - len(l.lstrip()) for l in rest)
    if indent == 0:
        return text
    return " " * indent + text


def syntactic_validity(chunks) -> dict:
    """Fraction of chunks that parse as standalone Python.

    The thesis claims AST chunking "maintains syntactic integrity"; this
    measures that claim directly rather than asserting it. A character chunk
    that slices through the middle of a function body will not parse; an AST
    chunk should. Dedented before parsing, because a method extracted from a
    class is legitimately indented and that is not a structural break.

    Reported as a Results-chapter metric in its own right.
    """
    import textwrap

    valid = 0
    for c in chunks:
        try:
            _pyast.parse(textwrap.dedent(_restore_first_line_indent(c.text)))
            valid += 1
        except (SyntaxError, ValueError, IndentationError):
            pass
    n = len(chunks)
    return {"n_chunks": n, "n_valid": valid, "validity_rate": (valid / n) if n else 0.0}


def summarise(chunks) -> dict:
    sizes = np.array([c.n_tokens for c in chunks], dtype=float)
    if sizes.size == 0:
        return {"n_chunks": 0}
    return {
        "n_chunks": int(sizes.size),
        "tokens_total": int(sizes.sum()),
        "tokens_mean": float(sizes.mean()),
        "tokens_median": float(np.median(sizes)),
        "tokens_std": float(sizes.std()),
        "tokens_p10": float(np.percentile(sizes, 10)),
        "tokens_p90": float(np.percentile(sizes, 90)),
        "tokens_min": int(sizes.min()),
        "tokens_max": int(sizes.max()),
        "node_types": dict(Counter(c.node_type for c in chunks).most_common()),
        **{f"syntax_{k}": v for k, v in syntactic_validity(chunks).items()
           if k != "n_chunks"},
    }
