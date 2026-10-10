"""Pipeline A - baseline fixed-length character chunking.

Uses LangChain's RecursiveCharacterTextSplitter exactly as specified in the
research proposal, with the length function bound to the Qwen tokenizer so the
500-token budget is a real token budget rather than an approximation.
"""
from __future__ import annotations

from .base import BaseChunker, Chunk

DEFAULT_SEPARATORS = ["\n\n", "\n", " ", ""]


class CharacterChunker(BaseChunker):
    name = "character"

    def __init__(
        self,
        counter,
        chunk_size_tokens: int = 500,
        chunk_overlap_tokens: int = 50,
        separators: list[str] | None = None,
        breadcrumbs: bool = True,
    ):
        super().__init__(counter, breadcrumbs)
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self._splitter = RecursiveCharacterTextSplitter(
            separators=separators or DEFAULT_SEPARATORS,
            chunk_size=chunk_size_tokens,
            chunk_overlap=chunk_overlap_tokens,
            length_function=counter.count,
            keep_separator=True,
        )

    def chunk(self, source: str, file_path: str = "<unknown>") -> list[Chunk]:
        chunks: list[Chunk] = []
        cursor = 0
        for piece in self._splitter.split_text(source):
            # Recover byte offsets so character and AST chunks are comparable
            # in the chunk-statistics table.
            idx = source.find(piece, max(0, cursor - self.chunk_overlap_tokens * 8))
            if idx < 0:
                idx = cursor
            chunks.append(
                Chunk(
                    text=piece,
                    file_path=file_path,
                    start_byte=idx,
                    end_byte=idx + len(piece),
                    node_type="text",
                    meta={"breadcrumb": file_path},
                )
            )
            cursor = idx + len(piece)
        return self._finalise(chunks)
