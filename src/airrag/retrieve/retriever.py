"""Hybrid BM25 + Dense + RRF retriever. Ported from OpenRAG."""

from __future__ import annotations

import logging

import numpy as np

from airrag.config import RetrieverConfig
from airrag.store.knowledge_store import KnowledgeStore
from airrag.types import RetrievedChunk

log = logging.getLogger(__name__)


class HybridRetriever:
    """BM25 + Dense + RRF fusion retriever."""

    def __init__(self, store: KnowledgeStore, config: RetrieverConfig):
        self._store = store
        self._config = config

    def retrieve(
        self, query: str, query_embedding: np.ndarray, top_k: int | None = None,
        collection: str | None = None,
    ) -> list[RetrievedChunk]:
        top_k = top_k or self._config.rerank_top_k

        log.info(f"Retriever: query='{query[:80]}', top_k={top_k}, collection={collection}")

        bm25_ids = self._store.search_bm25(query, self._config.bm25_top_k, collection=collection)
        dense_results = self._store.search_dense(query_embedding, self._config.dense_top_k, collection=collection)
        dense_ids = [cid for cid, _ in dense_results]

        log.info(f"Retriever: BM25={len(bm25_ids)} hits, Dense={len(dense_ids)} hits")

        # Log overlap between BM25 and dense
        overlap = set(bm25_ids) & set(dense_ids)
        if overlap:
            log.info(f"Retriever: {len(overlap)} chunks found by BOTH BM25 and dense")

        fused = self._rrf_fusion([bm25_ids, dense_ids], k=self._config.rrf_k)
        log.info(f"Retriever: RRF fusion produced {len(fused)} candidates (top_k={top_k})")

        top_ids = [doc_id for doc_id, _ in fused[:top_k]]
        chunk_map = self._store.get_chunks(top_ids)

        results = []
        for doc_id, score in fused[:top_k]:
            if doc_id in chunk_map:
                results.append(
                    RetrievedChunk(chunk=chunk_map[doc_id], score=score, rank=len(results))
                )

        if results:
            log.info(
                f"Retriever: returning {len(results)} chunks, "
                f"top score={results[0].score:.4f}, "
                f"top source='{results[0].chunk.source}' p{results[0].chunk.page_number}"
            )
        else:
            log.warning(f"Retriever: 0 chunks returned for query='{query[:80]}'")

        return results

    @staticmethod
    def _rrf_fusion(
        results_lists: list[list[int]], k: int = 60,
    ) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for results in results_lists:
            for rank, doc_id in enumerate(results):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)
