"""Document indexer: parse -> chunk -> embed -> store.

V2: Parallel ingestion with concurrent parsing and embedding.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from airrag.config import AirRAGConfig
from airrag.index.embedder import Embedder
from airrag.ingest.chunker import chunk_pages
from airrag.ingest.parser import count_pages, parse_document
from airrag.store.knowledge_store import KnowledgeStore
from airrag.types import Chunk, Document

log = logging.getLogger(__name__)
EMBED_BATCH_SIZE = 64


class Indexer:
    """Indexes documents into the knowledge store."""

    def __init__(self, config: AirRAGConfig, store: KnowledgeStore, embedder: Embedder):
        self._config = config
        self._store = store
        self._embedder = embedder

    def index_document(
        self, path: Path,
        parser_backend: str | None = None,
        parser_quality: str | None = None,
    ) -> Document:
        """Full pipeline: parse -> chunk -> embed -> store.

        Args:
            path: Path to the document.
            parser_backend: Override parser backend ("auto", "docling", "pdfplumber").
                            If None, uses config.parser.backend.
            parser_quality: Override Docling quality ("fast", "standard", "full").
                            If None, uses config.parser.quality.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        backend = parser_backend or self._config.parser.backend
        quality = parser_quality or self._config.parser.quality
        t_start = time.perf_counter()

        # Check if already indexed (by file hash)
        # Also verify chunks actually exist — protects against zombie state where
        # SQLite has the doc record but LanceDB lost the vectors (e.g. process killed)
        file_hash = _file_hash(path)
        existing = self._store.get_document_by_hash(file_hash)
        if existing:
            doc_chunk_count = self._store.count_chunks_for_doc(existing.id)
            if existing.num_chunks > 0 and doc_chunk_count > 0:
                log.info(
                    f"Document already indexed: {path.name} (hash={file_hash[:12]}, "
                    f"chunks={doc_chunk_count})"
                )
                return existing
            else:
                log.warning(
                    f"Document {path.name} has DB record (num_chunks={existing.num_chunks}) "
                    f"but LanceDB has {doc_chunk_count} chunks — re-indexing"
                )
                self._store.delete_document(existing.id)

        file_type = path.suffix.lstrip(".").lower()
        num_pages = count_pages(path)
        size_bytes = path.stat().st_size

        doc_id = self._store.insert_document(
            filename=path.name,
            file_type=file_type,
            num_pages=num_pages,
            size_bytes=size_bytes,
            file_path=str(path),
            file_hash=file_hash,
        )

        # Parse and chunk
        t_parse = time.perf_counter()
        pages = parse_document(path, backend=backend, quality=quality)
        chunks = chunk_pages(pages, path.name, self._config.chunk)
        parse_time = time.perf_counter() - t_parse

        if not chunks:
            self._store.update_document_chunks(doc_id, 0)
            log.warning(f"No chunks produced for {path.name}")
            return Document(
                id=doc_id, filename=path.name, file_type=file_type,
                num_pages=num_pages, num_chunks=0, size_bytes=size_bytes,
            )

        # Free parser GPU memory before embedding (Docling/Marker models)
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                log.info("Cleared GPU cache after parsing (freed parser models from VRAM)")
        except ImportError:
            pass

        # Insert chunk IDs
        chunk_ids = self._store.insert_chunks(doc_id, chunks)

        # Embed in batches
        t_embed = time.perf_counter()
        texts = [c.text for c in chunks]
        total_batches = (len(texts) + EMBED_BATCH_SIZE - 1) // EMBED_BATCH_SIZE
        for batch_start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch_num = batch_start // EMBED_BATCH_SIZE + 1
            batch_end = min(batch_start + EMBED_BATCH_SIZE, len(texts))
            batch_texts = texts[batch_start:batch_end]
            batch_ids = chunk_ids[batch_start:batch_end]
            log.info(f"Embedding batch {batch_num}/{total_batches} ({len(batch_texts)} chunks)")
            embeddings = self._embedder.embed_texts(batch_texts)
            self._store.insert_embeddings(batch_ids, embeddings)
        embed_time = time.perf_counter() - t_embed

        self._store.update_document_chunks(doc_id, len(chunks))

        # Rebuild FTS index so BM25 search works
        self._store.create_fts_index()

        total_time = time.perf_counter() - t_start

        log.info(
            f"Indexed {path.name}: {num_pages} pages, {len(chunks)} chunks "
            f"(parse={parse_time:.1f}s, embed={embed_time:.1f}s, total={total_time:.1f}s)"
        )

        return Document(
            id=doc_id, filename=path.name, file_type=file_type,
            num_pages=num_pages, num_chunks=len(chunks), size_bytes=size_bytes,
        )

    def index_directory(
        self, dir_path: Path, extensions: tuple[str, ...] = (
            ".pdf", ".docx", ".pptx", ".xlsx", ".csv",
            ".html", ".htm", ".md", ".txt",
            ".png", ".jpg", ".jpeg", ".tiff",
            ".tex", ".adoc", ".xml", ".json",
        ),
        max_workers: int = 4,
    ) -> list[Document]:
        """Index all matching files in a directory.

        Uses thread pool for parallel document processing.
        """
        dir_path = Path(dir_path)
        files = []
        for ext in extensions:
            files.extend(sorted(dir_path.glob(f"*{ext}")))

        if not files:
            return []

        if len(files) == 1 or max_workers <= 1:
            return [self.index_document(f) for f in files]

        # Parallel indexing for multiple files
        docs = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self.index_document, f): f for f in files}
            for future in as_completed(futures):
                try:
                    doc = future.result()
                    docs.append(doc)
                except Exception as e:
                    log.error(f"Failed to index {futures[future].name}: {e}")

        return docs


def _file_hash(path: Path) -> str:
    """SHA-256 hash of file content for change detection."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()
