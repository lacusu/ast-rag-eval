"""Chunker interface.

Both pipelines implement this one method. Everything downstream - embedding,
indexing, retrieval, prompting, generation, scoring - is shared code that
consumes `Chunk` objects and cannot tell which chunker produced them.

That property is the experimental control: it is what lets the thesis claim
the chunking strategy is the sole independent variable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    text: str                       # chunk body, WITHOUT the breadcrumb
    file_path: str
    start_byte: int = 0
    end_byte: int = 0
    node_type: str = "text"         # "text" for character chunks; AST node type otherwise
    n_tokens: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def rendered(self, breadcrumbs: bool = True) -> str:
        """What actually gets embedded and placed in the prompt."""
        if not breadcrumbs:
            return self.text
        trail = self.meta.get("breadcrumb") or self.file_path
        return f"# {trail}\n{self.text}"


class BaseChunker:
    name: str = "base"

    def __init__(self, counter, breadcrumbs: bool = True):
        self.counter = counter
        self.breadcrumbs = breadcrumbs

    def chunk(self, source: str, file_path: str = "<unknown>") -> list[Chunk]:
        raise NotImplementedError

    # -- shared helpers -------------------------------------------------
    def _finalise(self, chunks: list[Chunk]) -> list[Chunk]:
        out = []
        for c in chunks:
            if not c.text.strip():
                continue
            c.n_tokens = self.counter.count(c.rendered(self.breadcrumbs))
            out.append(c)
        return out
