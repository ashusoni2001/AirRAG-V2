"""Knowledge store: documents, chunks, embeddings using LanceDB.

V2: Replaces sqlite-vec + FTS5 with LanceDB for unified hybrid search.
Documents table stays in SQLite (simple CRUD).
Chunks + embeddings go to LanceDB (vector + FTS hybrid search).
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from airrag.types import Chunk, Document

log = logging.getLogger(__name__)


class KnowledgeStore:
    """Hybrid store: SQLite for documents/cache, LanceDB for chunks + vectors."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._sqlite_conn: sqlite3.Connection | None = None
        self._lance_db = None  # lancedb.DBConnection
        self._chunks_table = None  # lancedb.Table
        self._embedding_dim: int | None = None

    def connect(self, embedding_dim: int = 1024) -> None:
        import lancedb

        self._embedding_dim = embedding_dim

        # SQLite for documents + cache (simple CRUD)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._sqlite_conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._sqlite_conn.execute("PRAGMA journal_mode=WAL")
        self._sqlite_conn.execute("PRAGMA synchronous=NORMAL")
        self._create_sqlite_tables()

        # LanceDB for chunks + embeddings (hybrid search)
        lance_dir = str(self.db_path.parent / "lance_knowledge")
        self._lance_db = lancedb.connect(lance_dir)
        self._init_lance_table()

        log.info(f"KnowledgeStore connected: sqlite={self.db_path}, lance={lance_dir}")

    def close(self) -> None:
        if self._sqlite_conn:
            self._sqlite_conn.close()
            self._sqlite_conn = None
        self._lance_db = None
        self._chunks_table = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def conn(self) -> sqlite3.Connection:
        assert self._sqlite_conn is not None, "Call connect() first"
        return self._sqlite_conn

    # ── SQLite Schema (documents + cache) ───────────────────────────────────

    def _create_sqlite_tables(self) -> None:
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL DEFAULT 'pdf',
                file_path TEXT,
                num_pages INTEGER DEFAULT 0,
                num_chunks INTEGER DEFAULT 0,
                size_bytes INTEGER DEFAULT 0,
                file_hash TEXT,
                collection TEXT DEFAULT 'default',
                ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_text TEXT NOT NULL,
                query_embedding BLOB NOT NULL,
                response TEXT NOT NULL,
                model_id TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        self.conn.commit()

    # ── LanceDB Schema (chunks + embeddings) ────────────────────────────────

    def _init_lance_table(self) -> None:
        """Initialize or open the chunks table in LanceDB."""
        table_name = "chunks"
        existing = self._lance_db.list_tables() if hasattr(self._lance_db, 'list_tables') else self._lance_db.table_names()
        if table_name in existing:
            self._chunks_table = self._lance_db.open_table(table_name)
        else:
            # Create with empty schema — will be populated on first insert
            self._chunks_table = None
            log.info("LanceDB chunks table will be created on first insert")

    def _ensure_lance_table(self, embedding_dim: int) -> None:
        """Create the LanceDB table if it doesn't exist yet."""
        if self._chunks_table is not None:
            return

        schema = pa.schema([
            pa.field("chunk_id", pa.int64()),
            pa.field("doc_id", pa.int64()),
            pa.field("chunk_type", pa.utf8()),
            pa.field("text", pa.utf8()),
            pa.field("source", pa.utf8()),
            pa.field("char_offset", pa.int64()),
            pa.field("page_number", pa.int64()),
            pa.field("chapter", pa.utf8()),
            pa.field("collection", pa.utf8()),
            pa.field("vector", pa.list_(pa.float32(), embedding_dim)),
        ])
        self._chunks_table = self._lance_db.create_table(
            "chunks", schema=schema, mode="overwrite"
        )

    # ── Document Operations (SQLite) ────────────────────────────────────────

    def insert_document(
        self, filename: str, file_type: str, num_pages: int, size_bytes: int,
        file_path: str | None = None, file_hash: str | None = None,
        collection: str = "default",
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO documents (filename, file_type, file_path, num_pages, "
            "size_bytes, file_hash, collection) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (filename, file_type, file_path, num_pages, size_bytes, file_hash, collection),
        )
        self.conn.commit()
        return cur.lastrowid

    def update_document_chunks(self, doc_id: int, num_chunks: int) -> None:
        self.conn.execute(
            "UPDATE documents SET num_chunks = ? WHERE id = ?", (num_chunks, doc_id)
        )
        self.conn.commit()

    def list_documents(self, collection: str | None = None) -> list[Document]:
        if collection:
            rows = self.conn.execute(
                "SELECT id, filename, file_type, num_pages, num_chunks, size_bytes "
                "FROM documents WHERE collection = ?", (collection,)
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT id, filename, file_type, num_pages, num_chunks, size_bytes "
                "FROM documents"
            ).fetchall()
        return [
            Document(id=r[0], filename=r[1], file_type=r[2],
                     num_pages=r[3], num_chunks=r[4], size_bytes=r[5])
            for r in rows
        ]

    def get_document_by_hash(self, file_hash: str) -> Document | None:
        row = self.conn.execute(
            "SELECT id, filename, file_type, num_pages, num_chunks, size_bytes "
            "FROM documents WHERE file_hash = ?", (file_hash,)
        ).fetchone()
        if not row:
            return None
        return Document(id=row[0], filename=row[1], file_type=row[2],
                        num_pages=row[3], num_chunks=row[4], size_bytes=row[5])

    def list_collections(self) -> list[str]:
        """Return all distinct collection names."""
        rows = self.conn.execute(
            "SELECT DISTINCT collection FROM documents ORDER BY collection"
        ).fetchall()
        return [r[0] for r in rows]

    def delete_collection(self, collection: str) -> int:
        """Delete all documents and chunks in a collection. Returns count deleted."""
        doc_rows = self.conn.execute(
            "SELECT id FROM documents WHERE collection = ?", (collection,)
        ).fetchall()
        for (doc_id,) in doc_rows:
            if self._chunks_table is not None:
                try:
                    self._chunks_table.delete(f"doc_id = {doc_id}")
                except Exception as e:
                    log.warning(f"Failed to delete LanceDB chunks for doc {doc_id}: {e}")
        self.conn.execute("DELETE FROM documents WHERE collection = ?", (collection,))
        self.conn.commit()
        return len(doc_rows)

    def delete_document(self, doc_id: int) -> None:
        # Delete chunks from LanceDB
        if self._chunks_table is not None:
            try:
                self._chunks_table.delete(f"doc_id = {doc_id}")
            except Exception as e:
                log.warning(f"Failed to delete LanceDB chunks for doc {doc_id}: {e}")
        # Delete from SQLite
        self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        self.conn.commit()

    # ── Chunk Operations (LanceDB) ──────────────────────────────────────────

    def insert_chunks(
        self, doc_id: int, chunks: list[Chunk], collection: str = "default",
    ) -> list[int]:
        """Insert chunks into SQLite ID tracker. Returns chunk IDs.

        Embeddings are inserted separately via insert_embeddings().
        """
        # Ensure chunk_ids table exists
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS chunk_ids (
                chunk_id INTEGER PRIMARY KEY,
                doc_id INTEGER NOT NULL
            )
        """)

        ids = []
        row = self.conn.execute(
            "SELECT COALESCE(MAX(chunk_id), 0) FROM chunk_ids"
        ).fetchone()
        next_id = row[0] + 1 if row else 1

        for i, chunk in enumerate(chunks):
            cid = next_id + i
            self.conn.execute(
                "INSERT INTO chunk_ids (chunk_id, doc_id) VALUES (?, ?)",
                (cid, doc_id),
            )
            ids.append(cid)

        self.conn.commit()

        # Store chunk data (without embeddings) for later pairing
        self._pending_chunks = getattr(self, '_pending_chunks', {})
        for cid, chunk in zip(ids, chunks):
            self._pending_chunks[cid] = (doc_id, chunk, collection)

        return ids

    def insert_embeddings(self, chunk_ids: list[int], embeddings: np.ndarray) -> None:
        """Insert chunk text + embeddings into LanceDB."""
        self._ensure_lance_table(embeddings.shape[1])

        pending = getattr(self, '_pending_chunks', {})
        records = []
        for cid, emb in zip(chunk_ids, embeddings):
            if cid in pending:
                entry = pending.pop(cid)
                # Support both old (doc_id, chunk) and new (doc_id, chunk, collection) tuples
                if len(entry) == 3:
                    doc_id, chunk, collection = entry
                else:
                    doc_id, chunk = entry
                    collection = "default"
                records.append({
                    "chunk_id": cid,
                    "doc_id": doc_id,
                    "chunk_type": chunk.chunk_type,
                    "text": chunk.text,
                    "source": chunk.source,
                    "char_offset": chunk.char_offset,
                    "page_number": chunk.page_number or 0,
                    "chapter": chunk.chapter or "",
                    "collection": collection,
                    "vector": emb.tolist(),
                })

        if records:
            t0 = time.perf_counter()
            self._chunks_table.add(records)
            elapsed = time.perf_counter() - t0
            log.debug(f"Inserted {len(records)} chunks into LanceDB ({elapsed:.2f}s)")

    def get_chunk(self, chunk_id: int) -> Chunk | None:
        if self._chunks_table is None:
            return None
        try:
            results = (
                self._chunks_table.search()
                .where(f"chunk_id = {chunk_id}")
                .select(["chunk_id", "text", "source", "char_offset", "page_number", "chapter", "chunk_type"])
                .limit(1)
                .to_list()
            )
            if not results:
                return None
            r = results[0]
            return Chunk(
                id=r["chunk_id"], text=r["text"], source=r["source"],
                char_offset=r["char_offset"], page_number=r["page_number"],
                chapter=r["chapter"], chunk_type=r["chunk_type"],
            )
        except Exception:
            return None

    def get_chunks(self, chunk_ids: list[int]) -> dict[int, Chunk]:
        if not chunk_ids or self._chunks_table is None:
            return {}
        # Build filter for multiple IDs
        id_filter = " OR ".join(f"chunk_id = {cid}" for cid in chunk_ids)
        try:
            results = (
                self._chunks_table.search()
                .where(id_filter)
                .select(["chunk_id", "text", "source", "char_offset", "page_number", "chapter", "chunk_type"])
                .limit(len(chunk_ids))
                .to_list()
            )
            return {
                r["chunk_id"]: Chunk(
                    id=r["chunk_id"], text=r["text"], source=r["source"],
                    char_offset=r["char_offset"], page_number=r["page_number"],
                    chapter=r["chapter"], chunk_type=r["chunk_type"],
                )
                for r in results
            }
        except Exception as e:
            log.warning(f"get_chunks failed: {e}")
            return {}

    def count_chunks(self) -> int:
        if self._chunks_table is None:
            return 0
        try:
            return self._chunks_table.count_rows()
        except Exception:
            return 0

    # ── Search Operations (LanceDB Hybrid) ──────────────────────────────────

    def search_dense(
        self, query_embedding: np.ndarray, top_k: int = 100,
        collection: str | None = None,
    ) -> list[tuple[int, float]]:
        """Vector similarity search. Returns [(chunk_id, distance), ...]."""
        if self._chunks_table is None:
            return []
        try:
            q = (
                self._chunks_table
                .search(query_embedding.tolist())
                .metric("cosine")
            )
            if collection:
                q = q.where(f"collection = '{collection}'")
            results = (
                q.limit(top_k)
                .select(["chunk_id"])
                .to_list()
            )
            return [(r["chunk_id"], r.get("_distance", 0.0)) for r in results]
        except Exception as e:
            log.warning(f"Dense search failed: {e}")
            return []

    def search_bm25(
        self, query: str, top_k: int = 100, collection: str | None = None,
    ) -> list[int]:
        """Full-text search using LanceDB FTS. Returns [chunk_id, ...]."""
        if self._chunks_table is None:
            return []
        # Clean query for FTS
        safe_q = re.sub(r"[^\w\s]", " ", query).strip()
        if not safe_q:
            return []
        try:
            q = (
                self._chunks_table
                .search(safe_q, query_type="fts")
            )
            if collection:
                q = q.where(f"collection = '{collection}'")
            results = (
                q.limit(top_k)
                .select(["chunk_id"])
                .to_list()
            )
            return [r["chunk_id"] for r in results]
        except Exception as e:
            # FTS index might not exist yet
            log.debug(f"BM25 search failed (FTS index may need creation): {e}")
            return []

    def search_hybrid(
        self, query: str, query_embedding: np.ndarray, top_k: int = 50,
        collection: str | None = None,
    ) -> list[tuple[int, float]]:
        """LanceDB hybrid search: vector + FTS combined via RRF.

        Runs both dense vector search and full-text search independently,
        then fuses results using Reciprocal Rank Fusion (RRF).

        Returns [(chunk_id, score), ...] ranked by combined relevance.
        """
        if self._chunks_table is None:
            return []

        # Run both search modalities
        dense_results = self.search_dense(query_embedding, top_k=top_k, collection=collection)
        bm25_ids = self.search_bm25(query, top_k=top_k, collection=collection)

        # If one modality returns nothing, fall back to the other
        if not dense_results and not bm25_ids:
            return []
        if not bm25_ids:
            return [(cid, 1.0 - dist) for cid, dist in dense_results]
        if not dense_results:
            return [(cid, 1.0 / (60 + rank + 1)) for rank, cid in enumerate(bm25_ids)]

        # RRF fusion of both result lists
        rrf_k = 60
        scores: dict[int, float] = {}

        # Dense results: use rank order
        for rank, (cid, _dist) in enumerate(dense_results):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)

        # BM25 results: use rank order
        for rank, cid in enumerate(bm25_ids):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)

        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return fused[:top_k]

    def create_fts_index(self) -> None:
        """Create full-text search index on the text column."""
        if self._chunks_table is None:
            return
        try:
            self._chunks_table.create_fts_index("text", replace=True)
            log.info("Created FTS index on chunks table")
        except Exception as e:
            log.warning(f"Failed to create FTS index: {e}")

    # ── Cache Operations (SQLite) ───────────────────────────────────────────

    def get_cached_response(
        self, query_embedding: np.ndarray, threshold: float, model_id: str = ""
    ) -> str | None:
        import struct
        rows = self.conn.execute(
            "SELECT query_embedding, response FROM cache WHERE model_id = ?",
            (model_id,),
        ).fetchall()
        if not rows:
            return None

        best_sim = -1.0
        best_response = None
        q_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)

        for emb_bytes, response in rows:
            dim = len(emb_bytes) // 4
            cached_emb = np.array(struct.unpack(f"{dim}f", emb_bytes), dtype=np.float32)
            cached_norm = cached_emb / (np.linalg.norm(cached_emb) + 1e-10)
            sim = float(np.dot(q_norm, cached_norm))
            if sim > best_sim:
                best_sim = sim
                best_response = response

        if best_sim >= threshold:
            return best_response
        return None

    def store_cached_response(
        self, query_embedding: np.ndarray, query_text: str, response: str,
        model_id: str = "", max_entries: int = 10000,
    ) -> None:
        import struct
        emb_bytes = struct.pack(f"{len(query_embedding)}f", *query_embedding.tolist())
        self.conn.execute(
            "INSERT INTO cache (query_text, query_embedding, response, model_id) VALUES (?, ?, ?, ?)",
            (query_text, emb_bytes, response, model_id),
        )
        count = self.conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        if count > max_entries:
            excess = count - max_entries
            self.conn.execute(
                "DELETE FROM cache WHERE id IN (SELECT id FROM cache ORDER BY created_at ASC LIMIT ?)",
                (excess,),
            )
        self.conn.commit()

    def clear_cache(self, model_id: str | None = None) -> None:
        if model_id is not None:
            self.conn.execute("DELETE FROM cache WHERE model_id = ?", (model_id,))
        else:
            self.conn.execute("DELETE FROM cache")
        self.conn.commit()

    # ── Utilities ──────────────────────────────────────────────────────────

    def drop_all(self) -> None:
        """Drop all data and recreate tables."""
        self.conn.executescript("""
            DROP TABLE IF EXISTS cache;
            DROP TABLE IF EXISTS chunk_ids;
            DROP TABLE IF EXISTS documents;
        """)
        self._create_sqlite_tables()
        # Recreate LanceDB table
        existing = self._lance_db.list_tables() if hasattr(self._lance_db, 'list_tables') else self._lance_db.table_names()
        if self._lance_db and "chunks" in existing:
            self._lance_db.drop_table("chunks")
        self._chunks_table = None
        self._init_lance_table()
