"""BGE-M3 full-capacity knowledge store.

Stores dense vectors, sparse weights, and ColBERT token vectors
in a separate LanceDB table ('chunks_m3') from the base pipeline.

Shares the same SQLite 'documents' table as KnowledgeStore.
This file does NOT modify knowledge_store.py.
"""

from __future__ import annotations

import json
import logging
import re
import struct
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from airrag.types import Chunk

log = logging.getLogger(__name__)

TABLE_NAME = "chunks_m3"


def _safe_int(value: Any, name: str = "value") -> int:
    """Validate and cast a value to int for use in filter expressions."""
    try:
        return int(value)
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"Expected integer for {name}, got {type(value).__name__}: {value!r}"
        ) from e


def _safe_collection_filter(collection: str) -> str:
    """Build a safe LanceDB WHERE clause for collection filtering."""
    if not collection or not isinstance(collection, str):
        raise ValueError(f"Invalid collection name: {collection!r}")
    if not re.match(r"^[\w\s.\-]+$", collection):
        raise ValueError(
            f"Collection name contains unsafe characters: {collection!r}. "
            f"Only alphanumeric, underscore, hyphen, dot, and space are allowed."
        )
    escaped = collection.replace("'", "''")
    return f"collection = '{escaped}'"


class SparseInvertedIndex:
    """In-memory inverted index for learned sparse retrieval.

    Maps token_id -> [(chunk_id, weight), ...] for fast sparse scoring.
    Built on startup from stored sparse weights, updated on insert.
    """

    def __init__(self) -> None:
        self._index: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self._doc_weights: dict[int, dict[str, float]] = {}

    def add(self, chunk_id: int, sparse_weights: dict[str, float]) -> None:
        """Add a document's sparse weights to the index."""
        self._doc_weights[chunk_id] = sparse_weights
        for token_id, weight in sparse_weights.items():
            self._index[token_id].append((chunk_id, weight))

    def remove_doc(self, doc_id: int, chunk_ids: list[int]) -> None:
        """Remove chunks belonging to a document from the index."""
        chunk_id_set = set(chunk_ids)
        for cid in chunk_ids:
            self._doc_weights.pop(cid, None)
        # Rebuild affected posting lists
        for token_id in list(self._index.keys()):
            self._index[token_id] = [
                (cid, w)
                for cid, w in self._index[token_id]
                if cid not in chunk_id_set
            ]
            if not self._index[token_id]:
                del self._index[token_id]

    def search(
        self,
        query_sparse: dict[str, float],
        top_k: int = 100,
        allowed_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Score all documents against query sparse weights.

        Returns [(chunk_id, score), ...] sorted by score descending.
        """
        scores: dict[int, float] = {}
        for token_id, q_weight in query_sparse.items():
            postings = self._index.get(token_id)
            if not postings:
                continue
            for chunk_id, d_weight in postings:
                if allowed_ids is not None and chunk_id not in allowed_ids:
                    continue
                scores[chunk_id] = scores.get(chunk_id, 0.0) + q_weight * d_weight

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def get_doc_weights(self, chunk_id: int) -> dict[str, float] | None:
        """Get sparse weights for a specific chunk."""
        return self._doc_weights.get(chunk_id)

    @property
    def num_chunks(self) -> int:
        return len(self._doc_weights)

    @property
    def vocab_size(self) -> int:
        return len(self._index)

    def clear(self) -> None:
        self._index.clear()
        self._doc_weights.clear()


class BGEM3Store:
    """Storage for BGE-M3 full-capacity embeddings.

    Uses a separate LanceDB table ('chunks_m3') with:
      - Dense vectors (1024d) for cosine search
      - Sparse weights (JSON) for learned term matching
      - ColBERT token vectors (packed binary) for late interaction

    Shares SQLite 'documents' table with KnowledgeStore.
    """

    def __init__(self, db_path: str | Path, colbert_dim: int = 128):
        self.db_path = Path(db_path)
        self._colbert_dim = colbert_dim
        self._lance_db = None
        self._table = None
        self._sparse_index = SparseInvertedIndex()
        self._write_lock = threading.Lock()
        self._pending_chunks: dict[int, tuple[int, Chunk, str]] = {}
        self._next_chunk_id: int = 1  # In-memory counter, initialized on connect
        self._collection_chunk_cache: dict[str, set[int]] = {}  # Cache for collection filtering

    def connect(self, embedding_dim: int = 1024) -> None:
        """Connect to LanceDB and build the sparse inverted index."""
        import lancedb

        self._embedding_dim = embedding_dim
        lance_dir = str(self.db_path.parent / "lance_knowledge_m3")
        self._lance_db = lancedb.connect(lance_dir)

        # Open or defer creation of the table
        raw = (
            self._lance_db.list_tables()
            if hasattr(self._lance_db, "list_tables")
            else self._lance_db.table_names()
        )
        existing = raw.tables if hasattr(raw, "tables") else list(raw)

        if TABLE_NAME in existing:
            self._table = self._lance_db.open_table(TABLE_NAME)
            self._init_chunk_id_counter()
            self._rebuild_sparse_index()
        else:
            self._table = None
            self._next_chunk_id = 1
            log.info("BGEM3 chunks table will be created on first insert")

        log.info(
            f"BGEM3Store connected: lance={lance_dir}, "
            f"sparse_index={self._sparse_index.num_chunks} chunks, "
            f"vocab={self._sparse_index.vocab_size} terms"
        )

    def close(self) -> None:
        """Release resources."""
        if self._pending_chunks:
            log.warning(
                f"BGEM3Store closing with {len(self._pending_chunks)} pending chunks"
            )
        self._pending_chunks.clear()
        self._sparse_index.clear()
        self._collection_chunk_cache.clear()
        self._lance_db = None
        self._table = None

    def _ensure_table(self) -> None:
        """Create the LanceDB table if it doesn't exist yet."""
        if self._table is not None:
            return

        schema = pa.schema(
            [
                pa.field("chunk_id", pa.int64()),
                pa.field("doc_id", pa.int64()),
                pa.field("chunk_type", pa.utf8()),
                pa.field("text", pa.utf8()),
                pa.field("source", pa.utf8()),
                pa.field("char_offset", pa.int64()),
                pa.field("page_number", pa.int64()),
                pa.field("chapter", pa.utf8()),
                pa.field("collection", pa.utf8()),
                pa.field("vector", pa.list_(pa.float32(), self._embedding_dim)),
                pa.field("sparse_weights", pa.utf8()),  # JSON string
                pa.field("colbert_blob", pa.binary()),  # packed fp16 vectors
            ]
        )
        self._table = self._lance_db.create_table(
            TABLE_NAME, schema=schema, mode="overwrite"
        )

    def _rebuild_sparse_index(self) -> None:
        """Load all sparse weights from LanceDB into the in-memory inverted index."""
        if self._table is None:
            return

        t0 = time.perf_counter()
        self._sparse_index.clear()

        try:
            rows = (
                self._table.search()
                .select(["chunk_id", "sparse_weights"])
                .limit(None)
                .to_list()
            )
        except Exception as e:
            log.warning(f"Failed to load sparse weights: {e}")
            return

        for row in rows:
            chunk_id = row["chunk_id"]
            try:
                weights = json.loads(row["sparse_weights"])
                self._sparse_index.add(chunk_id, weights)
            except (json.JSONDecodeError, TypeError) as e:
                log.warning(f"Bad sparse weights for chunk {chunk_id}: {e}")

        elapsed = time.perf_counter() - t0
        log.info(
            f"Sparse index rebuilt: {self._sparse_index.num_chunks} chunks, "
            f"{self._sparse_index.vocab_size} terms ({elapsed:.2f}s)"
        )

    # ── Chunk Insert (two-phase: insert_chunks → insert_embeddings) ────────

    def insert_chunks(
        self, doc_id: int, chunks: list[Chunk], collection: str = "default",
    ) -> list[int]:
        """Stage chunks for embedding. Returns chunk IDs.

        Uses the same SQLite chunk_ids table as KnowledgeStore for ID generation.
        Caller must provide pre-allocated IDs or use a shared ID source.
        """
        with self._write_lock:
            next_id = self._next_chunk_id

            ids = []
            for i, chunk in enumerate(chunks):
                cid = next_id + i
                ids.append(cid)
                self._pending_chunks[cid] = (doc_id, chunk, collection)

            # Advance counter past all assigned IDs
            self._next_chunk_id = next_id + len(chunks)

        return ids

    def insert_embeddings(
        self,
        chunk_ids: list[int],
        dense_embeddings: np.ndarray,
        sparse_weights_list: list[dict[str, float]],
        colbert_vecs_list: list[np.ndarray],
    ) -> None:
        """Insert chunks with all three representation types into LanceDB."""
        with self._write_lock:
            self._ensure_table()

            records = []
            missing = []
            for i, cid in enumerate(chunk_ids):
                if cid not in self._pending_chunks:
                    missing.append(cid)
                    continue

                doc_id, chunk, collection = self._pending_chunks.pop(cid)
                # Convert numpy float16/float32 to native Python float for JSON
                sparse_json = json.dumps({k: float(v) for k, v in sparse_weights_list[i].items()})
                colbert_packed = _pack_colbert(colbert_vecs_list[i])

                records.append(
                    {
                        "chunk_id": cid,
                        "doc_id": doc_id,
                        "chunk_type": chunk.chunk_type,
                        "text": chunk.text,
                        "source": chunk.source,
                        "char_offset": chunk.char_offset,
                        "page_number": chunk.page_number or 0,
                        "chapter": chunk.chapter or "",
                        "collection": collection,
                        "vector": dense_embeddings[i].tolist(),
                        "sparse_weights": sparse_json,
                        "colbert_blob": colbert_packed,
                    }
                )

                # Update in-memory sparse index (cast to native float for consistent precision)
                self._sparse_index.add(cid, {k: float(v) for k, v in sparse_weights_list[i].items()})

                # Update collection cache
                if collection in self._collection_chunk_cache:
                    self._collection_chunk_cache[collection].add(cid)

            if missing:
                log.error(
                    f"insert_embeddings: {len(missing)} chunk IDs not found in "
                    f"pending (first 5: {missing[:5]})"
                )

            if records:
                t0 = time.perf_counter()
                self._table.add(records)
                elapsed = time.perf_counter() - t0
                log.info(
                    f"Inserted {len(records)} chunks into BGEM3 store ({elapsed:.2f}s)"
                )

    # ── Search Operations ──────────────────────────────────────────────────

    def search_dense(
        self,
        query_embedding: np.ndarray,
        top_k: int = 100,
        collection: str | None = None,
    ) -> list[tuple[int, float]]:
        """Vector similarity search. Returns [(chunk_id, similarity), ...]."""
        if self._table is None:
            return []
        try:
            q = self._table.search(query_embedding.tolist()).metric("cosine")
            if collection:
                q = q.where(_safe_collection_filter(collection))
            results = q.limit(top_k).select(["chunk_id"]).to_list()
            # LanceDB cosine returns distance (0=identical, 2=opposite).
            # Convert to similarity (1=identical, 0=orthogonal) for consistent ranking.
            return [(r["chunk_id"], 1.0 - r.get("_distance", 0.0)) for r in results]
        except Exception as e:
            log.warning(f"BGEM3 dense search failed: {e}")
            return []

    def search_sparse(
        self,
        query_sparse: dict[str, float],
        top_k: int = 100,
        collection: str | None = None,
    ) -> list[tuple[int, float]]:
        """Sparse search using the in-memory inverted index.

        Returns [(chunk_id, score), ...] sorted descending.
        """
        # If collection filter needed, get allowed IDs first
        allowed_ids = None
        if collection:
            allowed_ids = self._get_collection_chunk_ids(collection)
            if not allowed_ids:
                return []

        return self._sparse_index.search(query_sparse, top_k, allowed_ids)

    def get_colbert_vecs(self, chunk_ids: list[int]) -> dict[int, np.ndarray]:
        """Load ColBERT token vectors for specific chunks.

        Returns {chunk_id: array(num_tokens, colbert_dim)}.
        Only loads the requested chunks — not the full index.
        """
        if not chunk_ids or self._table is None:
            return {}

        id_filter = " OR ".join(
            f"chunk_id = {_safe_int(cid, 'chunk_id')}" for cid in chunk_ids
        )
        try:
            results = (
                self._table.search()
                .where(id_filter)
                .select(["chunk_id", "colbert_blob"])
                .limit(len(chunk_ids))
                .to_list()
            )
            return {
                r["chunk_id"]: _unpack_colbert(r["colbert_blob"], self._colbert_dim)
                for r in results
                if r["colbert_blob"]
            }
        except Exception as e:
            log.warning(f"Failed to load ColBERT vectors: {e}")
            return {}

    def get_chunks(self, chunk_ids: list[int]) -> dict[int, Chunk]:
        """Retrieve chunk text/metadata by IDs."""
        if not chunk_ids or self._table is None:
            return {}

        id_filter = " OR ".join(
            f"chunk_id = {_safe_int(cid, 'chunk_id')}" for cid in chunk_ids
        )
        try:
            results = (
                self._table.search()
                .where(id_filter)
                .select([
                    "chunk_id", "text", "source", "char_offset",
                    "page_number", "chapter", "chunk_type",
                ])
                .limit(len(chunk_ids))
                .to_list()
            )
            return {
                r["chunk_id"]: Chunk(
                    id=r["chunk_id"],
                    text=r["text"],
                    source=r["source"],
                    char_offset=r["char_offset"],
                    page_number=r["page_number"],
                    chapter=r["chapter"],
                    chunk_type=r["chunk_type"],
                )
                for r in results
            }
        except Exception as e:
            log.warning(f"BGEM3 get_chunks failed: {e}")
            return {}

    def count_chunks(self) -> int:
        if self._table is None:
            return 0
        try:
            return self._table.count_rows()
        except Exception:
            return 0

    def count_chunks_for_doc(self, doc_id: int) -> int:
        if self._table is None:
            return 0
        try:
            return self._table.count_rows(f"doc_id = {_safe_int(doc_id, 'doc_id')}")
        except Exception:
            return 0

    def delete_doc_chunks(self, doc_id: int) -> None:
        """Delete all chunks for a document from LanceDB, sparse index, and pending chunks."""
        with self._write_lock:
            if self._table is None:
                # Still clean pending chunks even if table doesn't exist
                self._pending_chunks = {
                    k: v for k, v in self._pending_chunks.items() if v[0] != doc_id
                }
                return
            # Invalidate collection cache (chunks changing)
            self._collection_chunk_cache.clear()
            # Clean pending chunks for this doc (prevents memory leak on failed indexing)
            self._pending_chunks = {
                k: v for k, v in self._pending_chunks.items() if v[0] != doc_id
            }
            safe_id = _safe_int(doc_id, "doc_id")
            # Get chunk IDs to remove from sparse index
            try:
                rows = (
                    self._table.search()
                    .where(f"doc_id = {safe_id}")
                    .select(["chunk_id"])
                    .limit(None)
                    .to_list()
                )
                chunk_ids = [r["chunk_id"] for r in rows]
                self._sparse_index.remove_doc(doc_id, chunk_ids)
            except Exception as e:
                log.warning(f"Failed to get chunk IDs for sparse index cleanup: {e}")

            try:
                self._table.delete(f"doc_id = {safe_id}")
            except Exception as e:
                log.warning(f"Failed to delete BGEM3 chunks for doc {doc_id}: {e}")

    def create_fts_index(self) -> None:
        """Create FTS index on text column (for potential hybrid fallback)."""
        if self._table is None:
            return
        try:
            self._table.create_fts_index("text", replace=True)
            log.info("Created FTS index on BGEM3 chunks table")
        except Exception as e:
            log.warning(f"Failed to create FTS index on BGEM3 table: {e}")

    # ── Internal helpers ───────────────────────────────────────────────────

    def _init_chunk_id_counter(self) -> None:
        """Initialize the in-memory chunk ID counter from existing data.

        Called once on connect. After this, IDs are assigned from the counter
        without scanning the table.
        """
        if self._table is None:
            self._next_chunk_id = 1
            return
        try:
            all_rows = (
                self._table.search()
                .select(["chunk_id"])
                .limit(None)
                .to_list()
            )
            if all_rows:
                self._next_chunk_id = max(r["chunk_id"] for r in all_rows) + 1
            else:
                self._next_chunk_id = 1
        except Exception:
            self._next_chunk_id = 1

    def _get_next_chunk_id(self) -> int:
        """Return the next chunk ID from the in-memory counter. O(1)."""
        return self._next_chunk_id

    def _get_collection_chunk_ids(self, collection: str) -> set[int] | None:
        """Get all chunk IDs belonging to a collection. Cached after first lookup."""
        if self._table is None:
            return None

        # Return from cache if available
        if collection in self._collection_chunk_cache:
            return self._collection_chunk_cache[collection]

        try:
            rows = (
                self._table.search()
                .where(_safe_collection_filter(collection))
                .select(["chunk_id"])
                .limit(None)
                .to_list()
            )
            result = {r["chunk_id"] for r in rows}
            self._collection_chunk_cache[collection] = result
            return result
        except Exception:
            return None


# ── ColBERT packing/unpacking ──────────────────────────────────────────────


def _pack_colbert(colbert_vecs: np.ndarray) -> bytes:
    """Pack ColBERT token vectors into a binary blob.

    Format: [num_tokens (uint16)] [flat fp16 data]
    The dimension is known from config, so we only store num_tokens.
    """
    num_tokens = colbert_vecs.shape[0]
    fp16_data = colbert_vecs.astype(np.float16)
    header = struct.pack("<H", num_tokens)
    return header + fp16_data.tobytes()


def _unpack_colbert(blob: bytes, colbert_dim: int) -> np.ndarray:
    """Unpack a ColBERT binary blob back to numpy array.

    Returns array of shape (num_tokens, colbert_dim).
    """
    num_tokens = struct.unpack("<H", blob[:2])[0]
    data = np.frombuffer(blob[2:], dtype=np.float16)
    return data.reshape(num_tokens, colbert_dim)
