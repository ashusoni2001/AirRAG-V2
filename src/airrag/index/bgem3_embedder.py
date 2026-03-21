"""BGE-M3 full-capacity embedder using FlagEmbedding.

Produces three representations per text:
  - Dense: 1024d semantic vector (cosine similarity)
  - Sparse: learned term weights (replaces BM25)
  - ColBERT: per-token vectors projected to configurable dim (late interaction)

This is a SEPARATE flow from the existing SentenceTransformerEmbedder.
The existing embedder.py is NOT modified.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class BGEM3DocOutput:
    """Output from encoding documents."""

    dense: np.ndarray  # (n, 1024) float32
    sparse: list[dict[str, float]]  # [{token_id: weight}, ...]
    colbert: list[np.ndarray]  # [array(num_tokens, colbert_dim), ...]


@dataclass
class BGEM3QueryOutput:
    """Output from encoding a query."""

    dense: np.ndarray  # (1024,) float32
    sparse: dict[str, float]  # {token_id: weight}
    colbert: np.ndarray  # (num_tokens, colbert_dim)


class BGEM3Embedder:
    """Full-capacity BGE-M3 embedder via FlagEmbedding.

    Returns dense + sparse + ColBERT representations in a single forward pass.
    Thread-safe via encode lock (GPU model is not thread-safe).
    """

    DENSE_DIM = 1024

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        colbert_dim: int = 128,
        use_fp16: bool = True,
        batch_size: int = 32,
    ):
        from FlagEmbedding import BGEM3FlagModel

        self._colbert_dim = colbert_dim
        self._batch_size = batch_size
        self._encode_lock = threading.Lock()

        t0 = time.perf_counter()
        self._model = BGEM3FlagModel(model_name, use_fp16=use_fp16)
        elapsed = time.perf_counter() - t0

        log.info(
            f"BGEM3Embedder loaded: {model_name} "
            f"(dense={self.DENSE_DIM}d, colbert={colbert_dim}d, "
            f"fp16={use_fp16}, {elapsed:.1f}s)"
        )

    @property
    def dimension(self) -> int:
        return self.DENSE_DIM

    @property
    def colbert_dim(self) -> int:
        return self._colbert_dim

    def encode_documents(
        self, texts: list[str], batch_size: int | None = None,
    ) -> BGEM3DocOutput:
        """Encode document texts. Returns dense + sparse + ColBERT (projected).

        Retries with smaller batch on CUDA OOM.
        """
        bs = batch_size or self._batch_size

        with self._encode_lock:
            try:
                output = self._encode_batch(texts, bs)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                self._clear_gpu_cache()
                smaller_bs = max(1, bs // 2)
                log.warning(
                    f"CUDA OOM encoding {len(texts)} texts (batch={bs}). "
                    f"Retrying with batch_size={smaller_bs}."
                )
                output = self._encode_batch(texts, smaller_bs)

        return BGEM3DocOutput(
            dense=np.asarray(output["dense_vecs"], dtype=np.float32),
            sparse=output["lexical_weights"],
            colbert=self._project_colbert_list(output["colbert_vecs"]),
        )

    def encode_query(self, query: str) -> BGEM3QueryOutput:
        """Encode a single query. Returns dense + sparse + ColBERT (projected)."""
        with self._encode_lock:
            output = self._model.encode(
                [query],
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=True,
            )

        dense = np.asarray(output["dense_vecs"][0], dtype=np.float32)
        sparse = output["lexical_weights"][0]
        colbert = self._project_colbert(output["colbert_vecs"][0])

        return BGEM3QueryOutput(dense=dense, sparse=sparse, colbert=colbert)

    @staticmethod
    def compute_colbert_score(
        query_vecs: np.ndarray, doc_vecs: np.ndarray,
    ) -> float:
        """Compute ColBERT MaxSim score between query and document token vectors.

        MaxSim: for each query token, find the max cosine similarity across all
        document tokens. Average over query tokens to get the final score.

        Vectors are assumed to be L2-normalized (done in _project_colbert).
        No re-normalization here to avoid wasted computation.

        Args:
            query_vecs: (q_tokens, colbert_dim) — projected, normalized token vectors
            doc_vecs: (d_tokens, colbert_dim) — projected, normalized token vectors

        Returns:
            Average MaxSim score (higher = more relevant).
        """
        # Vectors are already normalized in _project_colbert, so dot product = cosine
        sim_matrix = query_vecs.astype(np.float32) @ doc_vecs.astype(np.float32).T

        # MaxSim: max similarity per query token, then average
        max_sim_per_token = sim_matrix.max(axis=1)
        return float(max_sim_per_token.mean())

    @staticmethod
    def compute_sparse_score(
        query_sparse: dict[str, float], doc_sparse: dict[str, float],
    ) -> float:
        """Compute sparse matching score (dot product of shared terms).

        Args:
            query_sparse: {token_id: weight} from query encoding.
            doc_sparse: {token_id: weight} from document encoding.

        Returns:
            Sum of weight products for matching terms.
        """
        score = 0.0
        # Iterate over the smaller dict for efficiency
        if len(query_sparse) > len(doc_sparse):
            query_sparse, doc_sparse = doc_sparse, query_sparse
        for token_id, q_weight in query_sparse.items():
            d_weight = doc_sparse.get(token_id)
            if d_weight is not None:
                score += q_weight * d_weight
        return score

    def _encode_batch(self, texts: list[str], batch_size: int) -> dict:
        """Run the model encode with all 3 outputs."""
        return self._model.encode(
            texts,
            batch_size=batch_size,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=True,
        )

    def _project_colbert(self, colbert_vecs: np.ndarray) -> np.ndarray:
        """Project ColBERT vectors from 1024d to colbert_dim.

        Uses truncation (first N dimensions). This is a lossy approximation —
        transformer dimensions are NOT variance-ordered. Empirical testing
        shows ranking discrimination is preserved at 128d (verified: relevant
        docs still score higher than irrelevant). Re-normalizes after truncation
        to ensure valid cosine similarity in compute_colbert_score.
        """
        # Normalize in float32 for precision, then cast to float16 for storage
        projected = colbert_vecs[:, : self._colbert_dim].astype(np.float32)
        norms = np.linalg.norm(projected, axis=1, keepdims=True)
        normalized = projected / (norms + 1e-8)
        return normalized.astype(np.float16)

    def _project_colbert_list(
        self, colbert_vecs_list: list[np.ndarray],
    ) -> list[np.ndarray]:
        """Project a batch of ColBERT vectors."""
        return [self._project_colbert(cv) for cv in colbert_vecs_list]

    @staticmethod
    def _clear_gpu_cache() -> None:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
