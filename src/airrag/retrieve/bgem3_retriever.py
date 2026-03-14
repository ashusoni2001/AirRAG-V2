"""BGE-M3 three-stage retriever.

Stage 1: Dense + Sparse + RRF fusion → top-N candidates
Stage 2: ColBERT MaxSim reranking → top-M
Stage 3: CrossEncoder reranking → final top-K (reuses existing reranker)

This is a SEPARATE flow from the existing HybridRetriever.
The existing retriever.py is NOT modified.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from airrag.index.bgem3_embedder import BGEM3Embedder, BGEM3QueryOutput
from airrag.store.bgem3_store import BGEM3Store
from airrag.types import RetrievedChunk

log = logging.getLogger(__name__)


class BGEM3Retriever:
    """Three-stage retrieval pipeline using BGE-M3 full capacity.

    Stage 1 modes (configurable):
      - "dense":        dense cosine only
      - "sparse":       learned sparse only
      - "dense+sparse": RRF fusion of both (default, recommended)

    Stage 2 (optional): ColBERT MaxSim reranking
    Stage 3 (optional): CrossEncoder reranking (uses existing reranker)
    """

    def __init__(
        self,
        store: BGEM3Store,
        embedder: BGEM3Embedder,
        retrieval_mode: str = "dense+sparse",
        rrf_k: int = 60,
    ):
        self._store = store
        self._embedder = embedder
        self._retrieval_mode = retrieval_mode
        self._rrf_k = rrf_k

    def retrieve(
        self,
        query_output: BGEM3QueryOutput,
        stage1_top_k: int = 100,
        colbert_top_k: int | None = None,
        collection: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run stage 1 (dense+sparse retrieval) and optionally stage 2 (ColBERT).

        Stage 3 (CrossEncoder) is handled by the pipeline layer, not here,
        since the reranker is a shared component.

        Args:
            query_output: Pre-computed query representations (dense, sparse, ColBERT).
            stage1_top_k: Number of candidates from stage 1.
            colbert_top_k: If set, apply ColBERT reranking and return this many.
            collection: Optional collection filter.

        Returns:
            List of RetrievedChunk, sorted by score descending.
        """
        # ── Stage 1: Dense + Sparse + RRF ──────────────────────────────────
        t0 = time.perf_counter()

        if self._retrieval_mode == "dense":
            candidates = self._retrieve_dense(
                query_output.dense, stage1_top_k, collection
            )
        elif self._retrieval_mode == "sparse":
            candidates = self._retrieve_sparse(
                query_output.sparse, stage1_top_k, collection
            )
        elif self._retrieval_mode == "dense+sparse":
            candidates = self._retrieve_hybrid(
                query_output.dense, query_output.sparse,
                stage1_top_k, collection,
            )
        else:
            log.warning(
                f"Unknown retrieval_mode '{self._retrieval_mode}', "
                f"falling back to dense+sparse"
            )
            candidates = self._retrieve_hybrid(
                query_output.dense, query_output.sparse,
                stage1_top_k, collection,
            )

        stage1_time = time.perf_counter() - t0
        log.info(
            f"BGEM3 Stage 1 ({self._retrieval_mode}): "
            f"{len(candidates)} candidates ({stage1_time:.3f}s)"
        )

        if not candidates:
            return []

        # Fetch chunk text/metadata for candidates
        candidate_ids = [cid for cid, _ in candidates]
        chunk_map = self._store.get_chunks(candidate_ids)

        # ── Stage 2: ColBERT MaxSim Reranking (optional) ───────────────────
        # Only run ColBERT when it actually filters (reduces candidate count).
        # When colbert_top_k >= len(candidates), ColBERT only reorders but
        # the CrossEncoder (Stage 3) re-scores from scratch anyway, so the
        # reordering has no effect — just wasted disk reads + MaxSim computation.
        if colbert_top_k is not None and colbert_top_k < len(candidates):
            t1 = time.perf_counter()
            candidates = self._colbert_rerank(
                query_output.colbert, candidate_ids, colbert_top_k,
            )
            stage2_time = time.perf_counter() - t1
            candidate_ids = [cid for cid, _ in candidates]
            log.info(
                f"BGEM3 Stage 2 (ColBERT): "
                f"{len(candidates)} candidates ({stage2_time:.3f}s)"
            )

        # Build RetrievedChunk results
        results = []
        for rank, (cid, score) in enumerate(candidates):
            chunk = chunk_map.get(cid)
            if chunk is not None:
                results.append(RetrievedChunk(chunk=chunk, score=score, rank=rank))

        if results:
            log.info(
                f"BGEM3 Retriever: returning {len(results)} chunks, "
                f"top score={results[0].score:.4f}, "
                f"top source='{results[0].chunk.source}' "
                f"p{results[0].chunk.page_number}"
            )
        else:
            log.warning("BGEM3 Retriever: 0 chunks returned")

        return results

    # ── Stage 1 implementations ────────────────────────────────────────────

    def _retrieve_dense(
        self, query_dense: np.ndarray, top_k: int, collection: str | None,
    ) -> list[tuple[int, float]]:
        """Dense-only retrieval via cosine similarity."""
        return self._store.search_dense(query_dense, top_k, collection)

    def _retrieve_sparse(
        self, query_sparse: dict[str, float], top_k: int, collection: str | None,
    ) -> list[tuple[int, float]]:
        """Sparse-only retrieval via learned term weights."""
        return self._store.search_sparse(query_sparse, top_k, collection)

    def _retrieve_hybrid(
        self,
        query_dense: np.ndarray,
        query_sparse: dict[str, float],
        top_k: int,
        collection: str | None,
    ) -> list[tuple[int, float]]:
        """Dense + Sparse with Reciprocal Rank Fusion."""
        dense_results = self._store.search_dense(query_dense, top_k, collection)
        sparse_results = self._store.search_sparse(query_sparse, top_k, collection)

        dense_ids = [cid for cid, _ in dense_results]
        sparse_ids = [cid for cid, _ in sparse_results]

        overlap = set(dense_ids) & set(sparse_ids)
        log.info(
            f"BGEM3 Hybrid: dense={len(dense_ids)}, sparse={len(sparse_ids)}, "
            f"overlap={len(overlap)}"
        )

        fused = self._rrf_fusion([dense_ids, sparse_ids], k=self._rrf_k)
        return fused[:top_k]

    # ── Stage 2: ColBERT reranking ─────────────────────────────────────────

    def _colbert_rerank(
        self,
        query_colbert: np.ndarray,
        candidate_ids: list[int],
        top_k: int,
    ) -> list[tuple[int, float]]:
        """Rerank candidates using ColBERT MaxSim scores.

        Loads ColBERT token vectors only for the candidate chunks (not all).
        """
        colbert_map = self._store.get_colbert_vecs(candidate_ids)

        if not colbert_map:
            log.warning("No ColBERT vectors found for candidates, skipping rerank")
            return [(cid, 0.0) for cid in candidate_ids[:top_k]]

        scored = []
        for cid in candidate_ids:
            doc_vecs = colbert_map.get(cid)
            if doc_vecs is None:
                scored.append((cid, 0.0))
                continue
            score = self._embedder.compute_colbert_score(query_colbert, doc_vecs)
            scored.append((cid, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    # ── Fusion ─────────────────────────────────────────────────────────────

    @staticmethod
    def _rrf_fusion(
        results_lists: list[list[int]], k: int = 60,
    ) -> list[tuple[int, float]]:
        """Reciprocal Rank Fusion across multiple ranked lists."""
        scores: dict[int, float] = {}
        for results in results_lists:
            for rank, doc_id in enumerate(results):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)
