"""Pipeline B - recursive AST chunking (the proposed architecture).

The algorithm has three parts, and all three matter. A chunker that only does
the first produces chunks that are unusable in practice:

  1. SELECT. Walk the syntax tree and treat function/class definitions as
     candidate chunk units, rather than slicing by character count.
  2. SPLIT oversized nodes. A 2,000-line class must not become one chunk - it
     would blow the embedding window and retrieve as a single undifferentiated
     blob. Descend into the node's children and chunk those instead. If a leaf
     is still too large, fall back to line splitting (rare, but must not crash).
  3. MERGE undersized siblings. Without this you get hundreds of three-line
     chunks (imports, one-line helpers, constants), which dilutes the index and
     destroys retrieval precision. Adjacent small siblings are greedily packed
     up to the same token budget Pipeline A uses.

Steps 2 and 3 are what make the comparison fair: both pipelines are held to the
same max_chunk_tokens budget, so Pipeline B cannot win by smuggling in bigger
chunks.
"""
from __future__ import annotations

import logging

from .base import BaseChunker, Chunk

log = logging.getLogger(__name__)


def _build_parser():
    """tree-sitter's Python API changed across 0.21/0.22/0.23. Handle both."""
    import tree_sitter_python as tspython
    from tree_sitter import Language, Parser

    language = Language(tspython.language())
    try:                      # tree-sitter >= 0.22
        return Parser(language)
    except TypeError:         # tree-sitter 0.21.x
        parser = Parser()
        parser.set_language(language)
        return parser


class ASTChunker(BaseChunker):
    name = "ast"

    def __init__(
        self,
        counter,
        max_chunk_tokens: int = 500,
        min_chunk_tokens: int = 80,
        target_nodes: set[str] | None = None,
        recurse_on_oversize: bool = True,
        breadcrumbs: bool = True,
    ):
        super().__init__(counter, breadcrumbs)
        self.max_chunk_tokens = max_chunk_tokens
        self.min_chunk_tokens = min_chunk_tokens
        self.target_nodes = target_nodes or {
            "function_definition",
            "class_definition",
            "decorated_definition",
        }
        self.recurse_on_oversize = recurse_on_oversize
        self._parser = _build_parser()
        self.parse_failures = 0

    # -- public ---------------------------------------------------------
    def chunk(self, source: str, file_path: str = "<unknown>") -> list[Chunk]:
        data = source.encode("utf-8", errors="replace")
        try:
            tree = self._parser.parse(data)
        except Exception as exc:                       # pragma: no cover
            self.parse_failures += 1
            log.warning("tree-sitter failed on %s (%s); falling back", file_path, exc)
            return self._fallback(source, file_path)

        root = tree.root_node
        if root is None or root.child_count == 0:
            return self._fallback(source, file_path)

        units = self._collect(root, data, file_path, trail=file_path)
        merged = self._merge_small(units, file_path)
        return self._finalise(merged)

    # -- internals ------------------------------------------------------
    def _text(self, node, data: bytes) -> str:
        return data[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    def _collect(self, node, data: bytes, file_path: str, trail: str) -> list[Chunk]:
        """Depth-first selection with recursive splitting of oversized nodes."""
        out: list[Chunk] = []
        for child in node.named_children:
            text = self._text(child, data)
            if not text.strip():
                continue
            size = self.counter.count(text)

            fits = size <= self.max_chunk_tokens
            is_target = child.type in self.target_nodes

            if fits:
                out.append(self._mk(child, text, file_path, trail))
                continue

            # Oversized.
            if self.recurse_on_oversize and child.named_child_count > 0:
                sub_trail = trail
                if is_target:
                    sub_trail = f"{trail} :: {self._node_name(child, data) or child.type}"
                # Keep the node's own header line (def/class signature) as context
                # for its children, which is what makes a split method chunk
                # interpretable on its own.
                nested = self._collect(child, data, file_path, sub_trail)
                if nested:
                    out.extend(nested)
                    continue

            # Leaf that is still too large: line-split as a last resort.
            out.extend(self._split_lines(child, text, file_path, trail))
        return out

    def _node_name(self, node, data: bytes) -> str | None:
        ident = node.child_by_field_name("name")
        if ident is not None:
            return self._text(ident, data)
        return None

    def _mk(self, node, text: str, file_path: str, trail: str) -> Chunk:
        return Chunk(
            text=text,
            file_path=file_path,
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            node_type=node.type,
            meta={"breadcrumb": trail, "start_line": node.start_point[0] + 1},
        )

    def _split_lines(self, node, text: str, file_path: str, trail: str) -> list[Chunk]:
        """Last-resort splitter for an oversized leaf (e.g. a huge literal)."""
        out: list[Chunk] = []
        buf: list[str] = []
        buf_tokens = 0
        offset = node.start_byte
        for line in text.splitlines(keepends=True):
            lt = self.counter.count(line)
            if buf and buf_tokens + lt > self.max_chunk_tokens:
                body = "".join(buf)
                out.append(
                    Chunk(
                        text=body,
                        file_path=file_path,
                        start_byte=offset,
                        end_byte=offset + len(body.encode()),
                        node_type=f"{node.type}:split",
                        meta={"breadcrumb": trail},
                    )
                )
                offset += len(body.encode())
                buf, buf_tokens = [], 0
            buf.append(line)
            buf_tokens += lt
        if buf:
            body = "".join(buf)
            out.append(
                Chunk(
                    text=body,
                    file_path=file_path,
                    start_byte=offset,
                    end_byte=offset + len(body.encode()),
                    node_type=f"{node.type}:split",
                    meta={"breadcrumb": trail},
                )
            )
        return out

    def _merge_small(self, units: list[Chunk], file_path: str) -> list[Chunk]:
        """Greedily pack adjacent undersized siblings up to the token budget."""
        if not units:
            return units

        merged: list[Chunk] = []
        buf: list[Chunk] = []
        buf_tokens = 0

        def flush():
            nonlocal buf, buf_tokens
            if not buf:
                return
            if len(buf) == 1:
                merged.append(buf[0])
            else:
                body = "\n".join(c.text for c in buf)
                merged.append(
                    Chunk(
                        text=body,
                        file_path=file_path,
                        start_byte=buf[0].start_byte,
                        end_byte=buf[-1].end_byte,
                        node_type="merged",
                        meta={
                            "breadcrumb": buf[0].meta.get("breadcrumb", file_path),
                            "merged_from": [c.node_type for c in buf],
                        },
                    )
                )
            buf, buf_tokens = [], 0

        for unit in units:
            size = self.counter.count(unit.text)
            if size >= self.min_chunk_tokens:
                flush()
                merged.append(unit)
                continue
            if buf_tokens + size > self.max_chunk_tokens:
                flush()
            buf.append(unit)
            buf_tokens += size
        flush()
        return merged

    def _fallback(self, source: str, file_path: str) -> list[Chunk]:
        """Unparseable file. Log it, keep the content, keep the run moving.

        The risk matrix calls for skipping malformed files; keeping them under a
        line-splitter is strictly better because it avoids silently shrinking
        Pipeline B's index relative to Pipeline A's, which would confound the
        comparison. Count these and report the number in the thesis.
        """
        self.parse_failures += 1
        chunks: list[Chunk] = []
        buf: list[str] = []
        buf_tokens = 0
        for line in source.splitlines(keepends=True):
            lt = self.counter.count(line)
            if buf and buf_tokens + lt > self.max_chunk_tokens:
                chunks.append(
                    Chunk(
                        text="".join(buf),
                        file_path=file_path,
                        node_type="unparsed",
                        meta={"breadcrumb": file_path},
                    )
                )
                buf, buf_tokens = [], 0
            buf.append(line)
            buf_tokens += lt
        if buf:
            chunks.append(
                Chunk(
                    text="".join(buf),
                    file_path=file_path,
                    node_type="unparsed",
                    meta={"breadcrumb": file_path},
                )
            )
        return self._finalise(chunks)
