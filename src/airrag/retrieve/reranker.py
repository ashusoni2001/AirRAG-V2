"""Reranking: CrossEncoder (primary) and FlashRank (lightweight fallback).

V2: FlashRank TinyBERT (default).
V3: Upgraded to BAAI/bge-reranker-v2-m3 via CrossEncoder (default).
    FlashRank kept as lightweight fallback for resource-constrained environments.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from airrag.types import RetrievedChunk

if TYPE_CHECKING:
    from airrag.config import RerankerConfig

log = logging.getLogger(__name__)


class CrossEncoderReranker:
    """GPU-accelerated cross-encoder reranker using sentence-transformers.

    Default model: BAAI/bge-reranker-v2-m3 (568M params, ~1.2GB VRAM).
    Significantly higher quality than FlashRank TinyBERT.
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)
        log.info(f"CrossEncoderReranker loaded: {model_name}")

    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int = 3,
        batch_size: int = 32,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        # Build query-passage pairs for the cross-encoder
        pairs = [(query, rc.chunk.text) for rc in chunks]

        # Score in batches to avoid VRAM spikes with many chunks
        try:
            raw_scores = self._predict_with_oom_retry(pairs, batch_size)
        except Exception as e:
            log.error(f"Reranker scoring failed: {e}. Returning chunks unranked.")
            return chunks[:top_k]

        # Sigmoid normalization: map raw logits to [0, 1] probabilities.
        # bge-reranker-v2-m3 outputs raw logits — without this, score-based
        # filtering (min_relevance_score) is meaningless.
        scores = 1.0 / (1.0 + np.exp(-np.asarray(raw_scores, dtype=np.float64)))

        # Pair scores with original chunks and sort descending
        scored = sorted(
            zip(scores, chunks), key=lambda x: x[0], reverse=True,
        )

        return [
            RetrievedChunk(chunk=rc.chunk, score=float(score), rank=rank)
            for rank, (score, rc) in enumerate(scored[:top_k])
        ]

    def _predict_with_oom_retry(self, pairs: list[tuple], batch_size: int) -> np.ndarray:
        """Run prediction with CUDA OOM retry (halve batch size and retry once)."""
        try:
            return self._predict_batched(pairs, batch_size)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            log.warning(f"CUDA OOM during reranking ({len(pairs)} pairs, batch={batch_size}). "
                        f"Clearing cache and retrying with batch_size={batch_size // 2}.")
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
            return self._predict_batched(pairs, max(1, batch_size // 2))

    def _predict_batched(self, pairs: list[tuple], batch_size: int) -> np.ndarray:
        """Score pairs in batches."""
        if len(pairs) <= batch_size:
            return np.asarray(self._model.predict(pairs))
        all_scores = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            all_scores.extend(self._model.predict(batch))
        return np.array(all_scores)


class FlashRankReranker:
    """FlashRank ONNX reranker (~4MB model). Lightweight fallback."""

    def __init__(self, model_name: str = "ms-marco-TinyBERT-L-2-v2"):
        from flashrank import Ranker
        self._ranker = Ranker(model_name=model_name)

    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int = 3,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        from flashrank import RerankRequest

        passages = [{"id": rc.chunk.id, "text": rc.chunk.text} for rc in chunks]
        reranked = self._ranker.rerank(RerankRequest(query=query, passages=passages))

        chunk_map = {rc.chunk.id: rc.chunk for rc in chunks}
        results = []
        for r in reranked[:top_k]:
            if r["id"] in chunk_map:
                results.append(
                    RetrievedChunk(chunk=chunk_map[r["id"]], score=r["score"], rank=len(results))
                )
        return results


class NoOpReranker:
    """Pass-through reranker (when disabled)."""

    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int = 3,
    ) -> list[RetrievedChunk]:
        return chunks[:top_k]


def create_reranker(config: RerankerConfig) -> CrossEncoderReranker | FlashRankReranker | NoOpReranker:
    """Factory function to create the appropriate reranker from config.

    Uses ``config.backend`` to select:
      - ``"cross-encoder"`` (default): GPU cross-encoder via sentence-transformers
      - ``"flashrank"``: lightweight ONNX FlashRank model
      - any other value or ``enabled=False``: NoOpReranker
    """
    if not config.enabled:
        return NoOpReranker()

    backend = getattr(config, "backend", "cross-encoder")

    if backend == "cross-encoder":
        try:
            return CrossEncoderReranker(model_name=config.model_name)
        except Exception as e:
            log.warning(f"CrossEncoder failed to load ({e}), falling back to FlashRank")
            try:
                return FlashRankReranker(model_name="ms-marco-TinyBERT-L-2-v2")
            except Exception as e2:
                log.warning(f"FlashRank also failed ({e2}), disabling reranking")
                return NoOpReranker()

    if backend == "flashrank":
        try:
            return FlashRankReranker(model_name=config.model_name)
        except Exception as e:
            log.warning(f"FlashRank failed to load ({e}), disabling reranking")
            return NoOpReranker()

    return NoOpReranker()
