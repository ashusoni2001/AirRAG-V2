"""Document indexer: parse -> chunk -> embed -> store.

V2: Parallel ingestion with concurrent parsing and embedding.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from airrag.config import AirRAGConfig, ChunkConfig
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
        collection: str = "default",
        rebuild_fts: bool = True,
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

        # Archive the original file to data/documents/ for citation linking
        archived_path = self._archive_document(path)

        doc_id = self._store.insert_document(
            filename=path.name,
            file_type=file_type,
            num_pages=num_pages,
            size_bytes=size_bytes,
            file_path=str(archived_path),
            file_hash=file_hash,
        )

        # Parse and chunk
        t_parse = time.perf_counter()

        if _should_use_docling_chunker(path, backend):
            # Docling path: convert → HybridChunker (structure-aware chunking)
            try:
                from airrag.ingest.parsers.docling_parser import convert_docling
                log.info(f"Using Docling HybridChunker path for {path.name}")
                dl_doc = convert_docling(path, quality=quality)
                chunks = _docling_chunk(
                    dl_doc, path.name, self._config.chunk,
                    embedder_model=self._config.embedder.model_name,
                )
            except Exception as e:
                log.warning(
                    f"Docling HybridChunker failed for {path.name}: {e}. "
                    f"Falling back to legacy chunker."
                )
                pages = parse_document(path, backend=backend, quality=quality)
                chunks = chunk_pages(pages, path.name, self._config.chunk)
        else:
            # Legacy path: parse_document → chunk_pages (pdfplumber, marker, auto)
            pages = parse_document(path, backend=backend, quality=quality)
            chunks = chunk_pages(pages, path.name, self._config.chunk)

        parse_time = time.perf_counter() - t_parse

        # Split oversized chunks first (large tables, code blocks extracted whole)
        chunks = _split_oversized_chunks(chunks, self._config.chunk)

        # Filter out noise chunks (page numbers, short headers, watermarks)
        # Runs AFTER split so sub-chunks from oversized splits are also filtered
        chunks = _filter_short_chunks(chunks, self._config.chunk)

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

        # Insert chunk IDs, embed, and store vectors.
        # If embedding fails mid-batch, clean up the document record and partial
        # data so we don't leave zombie state (SQLite has IDs but LanceDB missing vectors).
        chunk_ids = self._store.insert_chunks(doc_id, chunks, collection=collection)

        try:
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
        except Exception as e:
            log.error(
                f"Embedding failed for {path.name}: {e}. "
                f"Cleaning up partial data (doc_id={doc_id})."
            )
            self._store.delete_document(doc_id)
            raise

        self._store.update_document_chunks(doc_id, len(chunks))

        # Rebuild FTS index so BM25 search works (skip if caller will do it)
        if rebuild_fts:
            self._store.create_fts_index()

        # Invalidate query cache — new documents change retrieval results
        try:
            self._store.clear_cache()
            log.info("Cleared query cache after indexing new document")
        except Exception as e:
            log.warning(f"Failed to clear cache: {e}")

        total_time = time.perf_counter() - t_start

        log.info(
            f"Indexed {path.name}: {num_pages} pages, {len(chunks)} chunks "
            f"(parse={parse_time:.1f}s, embed={embed_time:.1f}s, total={total_time:.1f}s)"
        )

        return Document(
            id=doc_id, filename=path.name, file_type=file_type,
            num_pages=num_pages, num_chunks=len(chunks), size_bytes=size_bytes,
        )

    def _archive_document(self, path: Path) -> Path:
        """Copy the original file to the documents archive directory.

        Returns the archived path. If copy fails, returns the original path.
        """
        docs_dir = Path(self._config.storage.documents_dir)
        try:
            docs_dir.mkdir(parents=True, exist_ok=True)
            dest = docs_dir / path.name
            # Avoid overwriting if same name but different file — append hash suffix
            if dest.exists() and _file_hash(dest) != _file_hash(path):
                stem = path.stem
                suffix = path.suffix
                short_hash = _file_hash(path)[:8]
                dest = docs_dir / f"{stem}_{short_hash}{suffix}"
            if not dest.exists():
                shutil.copy2(path, dest)
                log.info(f"Archived document: {path.name} -> {dest}")
            return dest
        except Exception as e:
            log.warning(f"Failed to archive {path.name}: {e}. Using original path.")
            return path

    def index_directory(
        self, dir_path: Path, extensions: tuple[str, ...] = (
            ".pdf", ".docx", ".pptx", ".xlsx", ".csv",
            ".html", ".htm", ".md", ".txt",
            ".png", ".jpg", ".jpeg", ".tiff", ".tif",
            ".bmp", ".gif", ".webp",
            ".tex", ".adoc", ".xml", ".json",
            ".vtt",
            ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac",
            ".mp4", ".avi", ".mov", ".mkv",
            ".doc", ".ppt", ".xls", ".rtf",
            ".odt", ".ods", ".odp",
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
            docs = [self.index_document(f, rebuild_fts=False) for f in files]
        else:
            # Parallel indexing for multiple files
            docs = []
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(self.index_document, f, rebuild_fts=False): f for f in files}
                for future in as_completed(futures):
                    try:
                        doc = future.result()
                        docs.append(doc)
                    except Exception as e:
                        log.error(f"Failed to index {futures[future].name}: {e}")

        # Rebuild FTS once after all documents are indexed
        if docs:
            self._store.create_fts_index()
            log.info(f"Rebuilt FTS index after indexing {len(docs)} documents")

        return docs


def _filter_short_chunks(chunks: list[Chunk], config: ChunkConfig) -> list[Chunk]:
    """Drop chunks shorter than min_chunk_length (configured in tokens).

    Uses a conservative character approximation (1 token ≈ 4 chars) to avoid
    tokenizer overhead. This catches noise like page numbers, watermarks,
    and very short headers that add no retrieval value.
    """
    if not chunks or config.min_chunk_length <= 0:
        return chunks

    # Conservative: 1 token ≈ 4 chars for English text
    min_chars = config.min_chunk_length * 4

    kept = []
    dropped = []
    for c in chunks:
        if len(c.text.strip()) < min_chars:
            dropped.append(c)
        else:
            kept.append(c)

    if dropped:
        examples = [repr(c.text.strip()[:80]) for c in dropped[:3]]
        log.info(
            f"Filtered {len(dropped)} short chunks (< {config.min_chunk_length} tokens / "
            f"{min_chars} chars). Examples: {', '.join(examples)}"
        )

    return kept


def _split_oversized_chunks(chunks: list[Chunk], config: ChunkConfig) -> list[Chunk]:
    """Re-split chunks that exceed chunk_size (configured in tokens).

    The legacy chunker extracts tables and code blocks as whole chunks with no
    max limit. This post-filter catches those and re-splits them using LangChain
    RCTS. HybridChunker output is already within limits and passes through.

    Uses character approximation (1 token ≈ 4 chars) for the detection threshold,
    then uses the actual token-aware RCTS for the split itself.
    """
    if not chunks or config.chunk_size <= 0:
        return chunks

    max_chars = config.chunk_size * 4  # conservative character threshold

    result = []
    split_count = 0

    for c in chunks:
        if len(c.text.strip()) <= max_chars:
            result.append(c)
            continue

        # This chunk is oversized — re-split it
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name="cl100k_base",
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            )
            sub_texts = splitter.split_text(c.text)

            for sub_text in sub_texts:
                sub_text = sub_text.strip()
                if not sub_text:
                    continue
                result.append(Chunk(
                    id=0,
                    text=sub_text,
                    source=c.source,
                    char_offset=c.char_offset,
                    page_number=c.page_number,
                    chapter=c.chapter,
                    chunk_type=c.chunk_type,
                ))
            split_count += 1

        except Exception as e:
            # If splitting fails, keep the original oversized chunk
            log.warning(f"Failed to split oversized chunk ({len(c.text)} chars): {e}")
            result.append(c)

    if split_count > 0:
        log.info(
            f"Split {split_count} oversized chunks (> {config.chunk_size} tokens / "
            f"{max_chars} chars): {len(chunks)} → {len(result)} chunks"
        )

    return result


def _should_use_docling_chunker(path: Path, backend: str) -> bool:
    """Decide whether to use the Docling HybridChunker path.

    Uses HybridChunker when:
      - backend is explicitly "docling" (user chose Docling)
      - file is non-PDF and Docling-supported (DOCX, XLSX, etc.)

    Does NOT use HybridChunker when:
      - backend is "pdfplumber" or "marker" (no DoclingDocument available)
      - backend is "auto" with PDF (safest: keep existing behavior)
    """
    suffix = path.suffix.lower()

    # Non-PDF files that Docling supports → always use HybridChunker
    if suffix != ".pdf":
        try:
            from airrag.ingest.parsers.docling_parser import is_docling_supported
            if is_docling_supported(path):
                return True
        except ImportError:
            pass
        return False

    # PDF with explicit Docling backend → use HybridChunker
    if backend == "docling":
        return True

    return False


def _docling_chunk(
    dl_doc, source: str, config: ChunkConfig, embedder_model: str,
) -> list[Chunk]:
    """Convert a DoclingDocument into Chunk objects using Docling's HybridChunker.

    Args:
        dl_doc: A docling_core DoclingDocument object.
        source: Source filename for chunk metadata.
        config: ChunkConfig with chunk_size (used as max_tokens).
        embedder_model: Tokenizer name for token-aware sizing (e.g. "BAAI/bge-m3").

    Returns:
        List of Chunk objects ready for embedding.
    """
    from docling.chunking import HybridChunker
    from docling_core.types.doc import DocItemLabel

    chunker = HybridChunker(
        tokenizer=embedder_model,
        max_tokens=config.chunk_size,
    )

    # Exclude non-content labels: page headers/footers and table of contents.
    # These add noise to retrieval without contributing meaningful content.
    # (The legacy parse_docling() path already skips these at lines 252-257.)
    # Built from Docling's default label set minus noise — NOT set(DocItemLabel),
    # which would include chart/grading_scale/handwritten_text that Docling excludes.
    _CONTENT_LABELS = {
        DocItemLabel.CAPTION, DocItemLabel.CODE, DocItemLabel.FOOTNOTE,
        DocItemLabel.FORMULA, DocItemLabel.LIST_ITEM, DocItemLabel.PARAGRAPH,
        DocItemLabel.PICTURE, DocItemLabel.REFERENCE, DocItemLabel.SECTION_HEADER,
        DocItemLabel.TABLE, DocItemLabel.TEXT, DocItemLabel.TITLE,
        DocItemLabel.CHECKBOX_SELECTED, DocItemLabel.CHECKBOX_UNSELECTED,
        DocItemLabel.FORM, DocItemLabel.KEY_VALUE_REGION, DocItemLabel.EMPTY_VALUE,
    }

    doc_chunks = list(chunker.chunk(dl_doc, labels=_CONTENT_LABELS))
    log.info(f"HybridChunker produced {len(doc_chunks)} chunks from {source}")

    chunks: list[Chunk] = []
    for i, dc in enumerate(doc_chunks):
        text = dc.text.strip()
        if not text:
            continue

        # Extract page number from provenance
        page_number = None
        if dc.meta and dc.meta.doc_items:
            for doc_item in dc.meta.doc_items:
                if hasattr(doc_item, "prov") and doc_item.prov:
                    page_number = doc_item.prov[0].page_no
                    break

        # Extract chapter from headings
        chapter = ""
        if dc.meta and dc.meta.headings:
            chapter = dc.meta.headings[-1]  # deepest heading

        # Determine chunk type from doc_items labels
        chunk_type = "text"
        if dc.meta and dc.meta.doc_items:
            for doc_item in dc.meta.doc_items:
                label = getattr(doc_item, "label", None)
                if label is not None:
                    label_str = str(label).lower()
                    if "table" in label_str:
                        chunk_type = "table"
                        break
                    elif "code" in label_str:
                        chunk_type = "code"
                        break

        chunks.append(Chunk(
            id=0,
            text=text,
            source=source,
            char_offset=0,
            page_number=page_number,
            chapter=chapter,
            chunk_type=chunk_type,
        ))

    log.info(f"Docling chunking complete: {len(chunks)} chunks from {source}")
    return chunks


def _file_hash(path: Path) -> str:
    """SHA-256 hash of file content for change detection."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()
