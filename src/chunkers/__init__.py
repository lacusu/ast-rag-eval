from .base import Chunk, BaseChunker
from .character import CharacterChunker
from .ast_chunker import ASTChunker


def build_chunker(cfg: dict, counter) -> BaseChunker:
    """Factory. `cfg` is the merged pipeline config."""
    spec = cfg["chunker"]
    ctype = spec["type"]
    breadcrumbs = cfg.get("chunking", {}).get("breadcrumbs", True)

    if ctype == "character":
        return CharacterChunker(
            counter=counter,
            chunk_size_tokens=spec["chunk_size_tokens"],
            chunk_overlap_tokens=spec["chunk_overlap_tokens"],
            separators=spec.get("separators"),
            breadcrumbs=breadcrumbs,
        )
    if ctype == "ast":
        return ASTChunker(
            counter=counter,
            max_chunk_tokens=spec["max_chunk_tokens"],
            min_chunk_tokens=spec["min_chunk_tokens"],
            target_nodes=set(spec["target_nodes"]),
            recurse_on_oversize=spec.get("recurse_on_oversize", True),
            breadcrumbs=breadcrumbs,
        )
    raise ValueError(f"unknown chunker type: {ctype!r}")


__all__ = ["Chunk", "BaseChunker", "CharacterChunker", "ASTChunker", "build_chunker"]
