"""Per-instance in-memory vector index.

RepoBench is evaluated instance by instance: each instance has its own small
candidate corpus, so a persistent ChromaDB collection per instance would cost
more in setup than the search saves. We use exact cosine similarity over a
normalised matrix, which is also deterministic - an advantage over an ANN index
when the thesis claims reproducibility.

`ChromaIndex` is provided for the persistent, repository-scale case (Option 2 in
DECISIONS.md D-002), where corpora are large enough for ANN to pay off.
"""
from __future__ import annotations

import numpy as np


def select_within_budget(token_counts, budget: int) -> int:
    """Length of the longest ranked prefix whose token counts sum to <= `budget`.

    D-011: the matched-token-budget rule. Chunks are taken in rank order and the
    sweep stops at the first chunk that would overflow; no chunk is cut and none
    is skipped. Applied identically to both pipelines.
    """
    total = 0
    for n, tokens in enumerate(token_counts):
        if total + tokens > budget:
            return n
        total += tokens
    return len(token_counts)


class InMemoryIndex:
    """Exact cosine search. Deterministic, no ANN approximation."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks = []
        self._matrix = None

    def add(self, chunks, breadcrumbs: bool = True):
        self.chunks = list(chunks)
        if not self.chunks:
            self._matrix = None
            return
        texts = [c.rendered(breadcrumbs) for c in self.chunks]
        self._matrix = self.embedder.encode(texts)   # already L2-normalised

    def search(self, query: str, k: int):
        if self._matrix is None or not self.chunks:
            return []
        q = self.embedder.encode([query])[0]
        scores = self._matrix @ q
        k = min(k, len(self.chunks))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]           # stable, deterministic order
        return [(self.chunks[i], float(scores[i])) for i in top]


class ChromaIndex:
    """Persistent store, for the repository-scale variant."""

    def __init__(self, embedder, cfg: dict, collection: str):
        import chromadb

        self.embedder = embedder
        icfg = cfg["index"]
        self.client = chromadb.PersistentClient(path=icfg["persist_dir"])
        self.collection = self.client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": icfg.get("distance", "cosine")},
        )
        self._by_id = {}

    def add(self, chunks, breadcrumbs: bool = True):
        if not chunks:
            return
        texts = [c.rendered(breadcrumbs) for c in chunks]
        ids = [f"{c.file_path}:{c.start_byte}:{i}" for i, c in enumerate(chunks)]
        self._by_id = dict(zip(ids, chunks))
        self.collection.add(
            ids=ids,
            embeddings=self.embedder.encode(texts).tolist(),
            metadatas=[
                {"file_path": c.file_path, "node_type": c.node_type, "n_tokens": c.n_tokens}
                for c in chunks
            ],
        )

    def search(self, query: str, k: int):
        res = self.collection.query(
            query_embeddings=self.embedder.encode([query]).tolist(),
            n_results=k,
        )
        out = []
        for cid, dist in zip(res["ids"][0], res["distances"][0]):
            chunk = self._by_id.get(cid)
            if chunk is not None:
                out.append((chunk, 1.0 - float(dist)))
        return out


def build_index(cfg: dict, embedder, collection: str = "chunks"):
    """Construct the index named by `index.backend` in the configuration.

    "memory" is exact cosine over an in-memory normalised matrix: deterministic,
    and faster than building an approximate index at per-instance pool sizes.
    "chroma" is retained for the repository-scale variant that D-002 rejected;
    it is not used by any reported run.

    The factory exists so that the configuration describes what actually runs.
    Before this, `base.yaml` named chroma while the runner always built the
    in-memory index, which made the configuration misleading (D-019).
    """
    backend = cfg.get("index", {}).get("backend", "memory")
    if backend in ("memory", "exact"):
        return InMemoryIndex(embedder)
    if backend == "chroma":
        return ChromaIndex(embedder, cfg, collection)
    raise ValueError(f"unknown index backend: {backend!r}")
