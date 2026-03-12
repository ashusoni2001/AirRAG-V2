"""Embedding model abstraction.

V1: FastEmbed (CPU, ONNX) — kept as fallback.
V2: sentence-transformers (GPU-accelerated) — primary.
V3: Upgraded to BAAI/bge-m3 (1024-dim, multilingual, dense+sparse).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Protocol, runtime_checkable

import numpy as np

log = logging.getLogger(__name__)


@runtime_checkable
class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


def create_embedder(
    model_name: str = "BAAI/bge-m3",
    device: str = "auto",
    cache_dir: str | None = None,
) -> Embedder:
    """Factory: create the best available embedder.

    Tries sentence-transformers (GPU) first, falls back to FastEmbed (CPU).
    device: "auto" (detect GPU), "cuda", "cpu", or "mps"
    """
    try:
        return SentenceTransformerEmbedder(model_name, device=device, cache_dir=cache_dir)
    except Exception as e:
        log.warning(f"sentence-transformers unavailable ({e}), falling back to FastEmbed (CPU)")
        return FastEmbedEmbedder(model_name, cache_dir=cache_dir)


class SentenceTransformerEmbedder:
    """GPU-accelerated embedder using sentence-transformers.

    Supports query/passage asymmetry for models that use instruction prefixes
    (e.g., bge-m3, bge-large, e5 models).
    """

    # Models that benefit from a query instruction prefix.
    # For these models, embed_query() prepends the instruction to improve retrieval.
    _QUERY_INSTRUCTION_MODELS: dict[str, str] = {
        "BAAI/bge-m3": "Represent this sentence for searching relevant passages: ",
        "BAAI/bge-large-en-v1.5": "Represent this sentence: ",
        "BAAI/bge-base-en-v1.5": "Represent this sentence: ",
        "BAAI/bge-small-en-v1.5": "Represent this sentence: ",
    }

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "auto",
        cache_dir: str | None = None,
    ):
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            device = self._detect_device()

        kwargs = {"model_name_or_path": model_name, "device": device}
        if cache_dir:
            kwargs["cache_folder"] = cache_dir

        t0 = time.perf_counter()
        self._model = SentenceTransformer(**kwargs)
        self._dimension = self._model.get_sentence_embedding_dimension()
        self._device = device
        self._model_name = model_name

        # Resolve query instruction for this model
        self._query_instruction = self._QUERY_INSTRUCTION_MODELS.get(model_name, "")

        # Serialize GPU access — sentence-transformers model is not thread-safe.
        # Without this, ThreadPoolExecutor in index_directory() can cause CUDA
        # errors or OOM from concurrent encode() calls on the same GPU model.
        self._encode_lock = threading.Lock()

        elapsed = time.perf_counter() - t0
        log.info(
            f"Embedder loaded: {model_name} (dim={self._dimension}, "
            f"device={device}, query_prefix={'yes' if self._query_instruction else 'no'}, "
            f"{elapsed:.1f}s)"
        )

    @staticmethod
    def _detect_device() -> str:
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                vram = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / (1024**3)
                log.info(f"CUDA available: {gpu_name} ({vram:.1f} GB)")
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def device(self) -> str:
        return self._device

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed a list of texts (passages/documents). No instruction prefix.

        Returns L2-normalized embeddings. Retries with smaller batch on CUDA OOM.
        """
        with self._encode_lock:
            try:
                embeddings = self._model.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=len(texts) > 100,
                    normalize_embeddings=True,
                )
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                import gc
                import torch
                gc.collect()
                torch.cuda.empty_cache()
                smaller_batch = max(1, batch_size // 2)
                log.warning(
                    f"CUDA OOM during embedding ({len(texts)} texts, batch={batch_size}). "
                    f"Retrying with batch_size={smaller_batch}."
                )
                embeddings = self._model.encode(
                    texts,
                    batch_size=smaller_batch,
                    show_progress_bar=len(texts) > 100,
                    normalize_embeddings=True,
                )
        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query. Applies query instruction prefix if model supports it.

        Returns L2-normalized embedding.
        """
        text = self._query_instruction + query if self._query_instruction else query
        with self._encode_lock:
            emb = self._model.encode(text, normalize_embeddings=True)
        return np.asarray(emb, dtype=np.float32)


class FastEmbedEmbedder:
    """FastEmbed implementation (ONNX, CPU-only). Kept as fallback."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None):
        from fastembed import TextEmbedding

        kwargs = {"model_name": model_name}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self._model = TextEmbedding(**kwargs)
        dummy = np.array(list(self._model.embed(["test"]))[0])
        self._dimension = len(dummy)
        log.info(f"FastEmbed loaded: {model_name} (dim={self._dimension}, device=cpu)")

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def device(self) -> str:
        return "cpu"

    def embed_texts(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        embeddings = np.array(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / (norms + 1e-10)

    def embed_query(self, query: str) -> np.ndarray:
        emb = np.array(list(self._model.embed([query]))[0], dtype=np.float32)
        return emb / (np.linalg.norm(emb) + 1e-10)
