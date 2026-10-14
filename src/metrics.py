"""Evaluation metrics: EM, ES and TER.

Definitions are pinned here so the thesis and the code cannot drift apart.
Quote this module in the Methodology chapter.
"""
from __future__ import annotations

import re
from collections import Counter


def _norm(s: str) -> str:
    """Whitespace-collapsed form, for comparing generated code to a reference.

    Used by the generation metrics, where formatting differences are a mild
    but real quality signal and should not be erased entirely.
    """
    return re.sub(r"\s+", " ", s or "").strip()


def _norm_code(s: str) -> str:
    """All-whitespace-removed form, for asking whether a dependency is present.

    Retrieval EM asks a containment question: did the retriever fetch this
    cross-file definition at all? Indentation, line breaks and spacing inside
    signatures are irrelevant to that question, and collapsing runs of
    whitespace is not sufficient - `def foo( )` and `def foo()` must compare
    equal. Stripping whitespace entirely is the correct normalisation here.
    """
    return re.sub(r"\s+", "", s or "")


# -- Retrieval accuracy -------------------------------------------------
def retrieval_exact_match(retrieved_texts: list[str], gold_snippet: str) -> int:
    """1 if the gold cross-file dependency appears in the retrieved context.

    This is the Kronecker-delta formulation from the proposal: a binary
    indicator averaged over the dataset.
    """
    if not gold_snippet or not gold_snippet.strip():
        return 0
    gold = _norm_code(gold_snippet)
    haystack = _norm_code("\n".join(retrieved_texts))
    return int(gold in haystack)


def gold_line_coverage(gold_chunk_texts: list[str], gold_snippet: str) -> float:
    """Share of the gold snippet's lines present in the retrieved chunks, in [0, 1].

    Retrieval EM needs the whole gold snippet contiguous in the retrieved text,
    which is impossible once a gold larger than the chunk budget has been split
    (37% of instances; D-009). This asks the same question line by line. Lines
    are compared with all whitespace removed, as a multiset, so a repeated line
    is credited only as often as it was retrieved and chunk overlap cannot
    inflate the score. Callers pass only the retrieved chunks that were cut from
    the gold snippet itself, so a common line such as `return self` cannot be
    credited from an unrelated definition.
    """
    gold = Counter(l for l in map(_norm_code, (gold_snippet or "").splitlines()) if l)
    if not gold:
        return 0.0
    have = Counter(l for t in gold_chunk_texts for l in map(_norm_code, t.splitlines()) if l)
    return sum(min(n, have[l]) for l, n in gold.items()) / sum(gold.values())


# -- Generation quality -------------------------------------------------
def edit_similarity(generated: str, reference: str) -> float:
    """ES as defined in the proposal (Eq. 2): 1 - Levenshtein(a, b) / max(|a|, |b|).

    This is the thesis metric. RepoBench's own scorer uses an indel ratio
    instead (see `edit_similarity_repobench`); both are reported so the numbers
    can be set against the published ones (D-017).
    """
    from rapidfuzz.distance import Levenshtein

    a, b = _norm(generated), _norm(reference)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 1.0 - Levenshtein.distance(a, b) / max(len(a), len(b))


def edit_similarity_repobench(generated: str, reference: str) -> float:
    """RepoBench's form: rapidfuzz `fuzz.ratio` (indel-based) / 100, in [0, 1].

    Secondary, for comparison with published RepoBench numbers only.
    """
    from rapidfuzz import fuzz

    return fuzz.ratio(_norm(generated), _norm(reference)) / 100.0


def exact_match(generated: str, reference: str) -> int:
    return int(_norm(generated) == _norm(reference))


# -- Token efficiency ---------------------------------------------------
def token_efficiency_ratio(mean_context_tokens: float, accuracy: float) -> float:
    """TER = mean context tokens consumed per unit of accuracy. Lower is better.

    Always report alongside `accuracy_per_1k_tokens` and the two raw numbers:
    a ratio alone is easy to misread, and a bare TER with no underlying accuracy
    hides whether the system is cheap because it is efficient or cheap because
    it is wrong.
    """
    if accuracy <= 0:
        return float("inf")
    return mean_context_tokens / accuracy


def accuracy_per_1k_tokens(mean_context_tokens: float, accuracy: float) -> float:
    """The intuitive inverse of TER. Higher is better."""
    if mean_context_tokens <= 0:
        return 0.0
    return accuracy / (mean_context_tokens / 1000.0)
