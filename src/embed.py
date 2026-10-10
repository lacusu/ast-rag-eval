"""Embedding. Identical model and settings for both pipelines."""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)


class Embedder:
    def __init__(self, cfg: dict):
        from sentence_transformers import SentenceTransformer

        ecfg = cfg["embedding"]
        device = ecfg.get("device", "cpu")
        try:
            self.model = SentenceTransformer(
                ecfg["name"],
                trust_remote_code=ecfg.get("trust_remote_code", True),
                device=device,
            )
        except Exception as exc:
            log.warning("device %s unavailable (%s); falling back to cpu", device, exc)
            self.model = SentenceTransformer(
                ecfg["name"],
                trust_remote_code=ecfg.get("trust_remote_code", True),
                device="cpu",
            )
        if ecfg.get("max_seq_length"):
            self.model.max_seq_length = ecfg["max_seq_length"]
        self.batch_size = ecfg.get("batch_size", 32)

    def encode(self, texts: list[str]):
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
