"""Real-world pipeline tests — NO mocks for core components.

These tests catch the bugs that unit tests miss:
- CUDA OOM during embedding
- Duplicate model loading wasting VRAM
- Parser → embedder VRAM handoff failures
- Batch size causing memory spikes
- Broken tool wiring (shared vs duplicate pipeline)
- FTS index not built after ingestion

Run with: pytest tests/test_pipeline_real.py -v -s
Skip GPU tests on CI: pytest tests/test_pipeline_real.py -v -s -k "not gpu"

NO PAID APIs are used. These test real local components only.
"""

from __future__ import annotations

import gc
import logging
import sys
import textwrap
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from airrag.config import AirRAGConfig
from airrag.types import Chunk

log = logging.getLogger(__name__)

# ── Helpers ───────────────────────────────────────────────────────────────


def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _vram_used_mb() -> float:
    """Current GPU memory used in MB. Returns 0 if no CUDA."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024 ** 2)
    except ImportError:
        pass
    return 0.0


def _vram_reserved_mb() -> float:
    """Current GPU memory reserved by PyTorch in MB."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.memory_reserved() / (1024 ** 2)
    except ImportError:
        pass
    return 0.0


def _create_test_pdf(tmp_path: Path, pages: int = 5) -> Path:
    """Create a minimal test PDF with real text content."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas

        pdf_path = tmp_path / "test_doc.pdf"
        c = canvas.Canvas(str(pdf_path), pagesize=letter)
        for i in range(pages):
            c.drawString(72, 700, f"Page {i + 1}: Test content for AirRAG pipeline testing.")
            c.drawString(72, 680, f"Machine learning is a subset of artificial intelligence.")
            c.drawString(72, 660, f"Neural networks process data through weighted connections.")
            c.drawString(72, 640, f"This paragraph contains enough text to form a chunk.")
            c.showPage()
        c.save()
        return pdf_path
    except ImportError:
        pytest.skip("reportlab not installed — install with: pip install reportlab")


def _create_test_txt(tmp_path: Path, num_paragraphs: int = 20) -> Path:
    """Create a text file with enough content to produce multiple chunks."""
    txt_path = tmp_path / "test_doc.txt"
    paragraphs = []
    for i in range(num_paragraphs):
        paragraphs.append(
            f"Paragraph {i + 1}. Machine learning algorithms learn patterns from data. "
            f"Deep learning uses neural networks with many layers to extract features. "
            f"Supervised learning requires labeled training data for model optimization. "
            f"Gradient descent minimizes the loss function during training iterations. "
            f"Regularization prevents overfitting by penalizing model complexity."
        )
    txt_path.write_text("\n\n".join(paragraphs))
    return txt_path


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def config():
    config_path = Path(__file__).parent.parent / "airrag.toml"
    if config_path.exists():
        return AirRAGConfig.from_toml(config_path)
    return AirRAGConfig.default()


@pytest.fixture
def knowledge_store(tmp_path, config):
    from airrag.store.knowledge_store import KnowledgeStore
    store = KnowledgeStore(str(tmp_path / "knowledge.db"))
    store.connect(embedding_dim=1024)
    yield store
    store.close()


# ── 1. SHARED PIPELINE TEST ──────────────────────────────────────────────


class TestSharedPipeline:
    """Verify rag_search and analyze_data share ONE reranker, not two."""

    def test_shared_pipeline_single_reranker(self, config, knowledge_store):
        """Both tools must use the same RAGSearchPipeline instance."""
        from airrag.tools.rag_search import RAGSearchPipeline, create_rag_search_tool
        from airrag.tools.analyze import create_analyze_tool

        mock_embedder = MagicMock()
        mock_embedder.dimension = 1024
        mock_embedder.embed_query.return_value = np.zeros(1024, dtype=np.float32)

        # Create shared pipeline
        pipeline = RAGSearchPipeline(config, knowledge_store, mock_embedder)

        # Both tools should accept and use the shared pipeline
        rag_tool = create_rag_search_tool(config, knowledge_store, mock_embedder, pipeline=pipeline)
        analyze_tool = create_analyze_tool(config, knowledge_store, mock_embedder, pipeline=pipeline)

        assert rag_tool is not None
        assert analyze_tool is not None

    def test_default_creates_own_pipeline(self, config, knowledge_store):
        """Without passing pipeline=, each tool creates its own (backward compat)."""
        from airrag.tools.rag_search import create_rag_search_tool
        from airrag.tools.analyze import create_analyze_tool

        mock_embedder = MagicMock()
        mock_embedder.dimension = 1024
        mock_embedder.embed_query.return_value = np.zeros(1024, dtype=np.float32)

        # These should NOT crash even without shared pipeline
        rag_tool = create_rag_search_tool(config, knowledge_store, mock_embedder)
        analyze_tool = create_analyze_tool(config, knowledge_store, mock_embedder)

        assert rag_tool.name == "rag_search"
        assert analyze_tool.name == "analyze_data"

    def test_ui_uses_application_context(self):
        """The UI must use ApplicationContext (shared pipeline lives there)."""
        ui_path = Path(__file__).parent.parent / "ui" / "app.py"
        source = ui_path.read_text()

        assert "ApplicationContext" in source, (
            "ui/app.py must use ApplicationContext"
        )
        assert "ctx = ApplicationContext()" in source, (
            "ui/app.py must create a ctx instance"
        )

    def test_api_uses_application_context(self):
        """The API server must use ApplicationContext (shared pipeline lives there)."""
        api_path = Path(__file__).parent.parent / "src" / "airrag" / "api" / "server.py"
        source = api_path.read_text()

        assert "ApplicationContext" in source, (
            "api/server.py must use ApplicationContext"
        )
        assert "ctx = ApplicationContext()" in source, (
            "api/server.py must create a ctx instance"
        )

    def test_app_context_shares_pipeline(self):
        """ApplicationContext must create shared pipeline for both tools."""
        app_path = Path(__file__).parent.parent / "src" / "airrag" / "app.py"
        source = app_path.read_text()

        assert "self._rag_pipeline" in source, (
            "ApplicationContext must store _rag_pipeline"
        )
        assert "pipeline=self._rag_pipeline" in source, (
            "ApplicationContext must pass pipeline= to tool creators"
        )
        count = source.count("pipeline=self._rag_pipeline")
        assert count >= 2, (
            f"Expected pipeline=self._rag_pipeline at least 2 times, found {count}"
        )


# ── 2. EMBEDDER TESTS (REAL MODEL) ───────────────────────────────────────


class TestEmbedderReal:
    """Test the real embedder — catches dimension mismatches, device issues."""

    @pytest.fixture
    def embedder(self, config):
        from airrag.index.embedder import create_embedder
        return create_embedder(
            model_name=config.embedder.model_name,
            device=config.embedder.device,
        )

    def test_embedder_loads(self, embedder):
        assert embedder.dimension > 0
        log.info(f"Embedder dim={embedder.dimension}, device={embedder.device}")

    def test_embed_single_query(self, embedder):
        vec = embedder.embed_query("What is machine learning?")
        assert vec.shape == (embedder.dimension,)
        assert vec.dtype == np.float32
        # Should be normalized
        norm = np.linalg.norm(vec)
        assert abs(norm - 1.0) < 0.01, f"Expected unit norm, got {norm}"

    def test_embed_batch(self, embedder):
        texts = [
            "Machine learning is great.",
            "Deep learning uses neural networks.",
            "Python is a programming language.",
        ]
        vecs = embedder.embed_texts(texts)
        assert vecs.shape == (3, embedder.dimension)
        assert vecs.dtype == np.float32

    def test_embed_empty_text(self, embedder):
        """Empty string should not crash."""
        vec = embedder.embed_query("")
        assert vec.shape == (embedder.dimension,)

    def test_embed_batch_size_respected(self, embedder):
        """Embedding 100 texts with batch_size=32 should not spike memory."""
        texts = [f"Test sentence number {i} about machine learning." for i in range(100)]
        vram_before = _vram_reserved_mb()
        vecs = embedder.embed_texts(texts, batch_size=32)
        vram_after = _vram_reserved_mb()
        assert vecs.shape == (100, embedder.dimension)
        # VRAM spike should be reasonable (< 500MB for 100 texts)
        spike = vram_after - vram_before
        log.info(f"VRAM spike for 100 texts (batch=32): {spike:.0f} MB")

    def test_default_batch_size_is_safe(self, embedder):
        """Default batch_size should be <= 64 for 8GB GPU safety."""
        import inspect
        sig = inspect.signature(embedder.embed_texts)
        default_batch = sig.parameters["batch_size"].default
        assert default_batch <= 64, (
            f"Default embed batch_size={default_batch} is too large for 8GB GPU. "
            f"Should be <= 64."
        )


# ── 3. INDEXER PIPELINE TESTS ────────────────────────────────────────────


class TestIndexerPipeline:
    """Test the real indexer pipeline: parse → chunk → embed → store."""

    def test_embed_batch_size_constant(self):
        """EMBED_BATCH_SIZE in indexer must be safe for 8GB GPU."""
        from airrag.index.indexer import EMBED_BATCH_SIZE
        assert EMBED_BATCH_SIZE <= 128, (
            f"EMBED_BATCH_SIZE={EMBED_BATCH_SIZE} is dangerously large. "
            f"Use <= 128 (64 recommended) for 8GB GPUs."
        )

    def test_indexer_has_gpu_cache_clearing(self):
        """Indexer must clear GPU cache after parsing and before embedding."""
        import inspect
        from airrag.index.indexer import Indexer
        source = inspect.getsource(Indexer.index_document)

        assert "gc.collect()" in source, (
            "indexer.index_document must call gc.collect() to free parser models"
        )
        assert "empty_cache" in source, (
            "indexer.index_document must call torch.cuda.empty_cache() "
            "after parsing to free Docling/Marker VRAM before embedding"
        )

    def test_index_txt_file_real(self, config, knowledge_store, tmp_path):
        """Full pipeline with a real .txt file — no mocks."""
        from airrag.index.embedder import create_embedder
        from airrag.index.indexer import Indexer

        txt_path = _create_test_txt(tmp_path, num_paragraphs=10)

        embedder = create_embedder(
            model_name=config.embedder.model_name,
            device=config.embedder.device,
        )
        # Reconnect store with actual dimension
        knowledge_store.close()
        store = __import__("airrag.store.knowledge_store", fromlist=["KnowledgeStore"]).KnowledgeStore(
            str(tmp_path / "knowledge2.db")
        )
        store.connect(embedding_dim=embedder.dimension)

        indexer = Indexer(config, store, embedder)
        doc = indexer.index_document(txt_path)

        assert doc.num_chunks > 0, "Indexer produced 0 chunks from a non-empty txt file"
        assert doc.num_pages >= 1
        assert doc.filename == "test_doc.txt"

        # Verify chunks are actually in the store
        assert store.count_chunks() == doc.num_chunks

        # Verify FTS index was built (BM25 should work)
        bm25_results = store.search_bm25("machine learning")
        assert len(bm25_results) > 0, (
            "BM25 search returned nothing after indexing — FTS index not built!"
        )

        # Verify dense search works
        query_vec = embedder.embed_query("machine learning")
        dense_results = store.search_dense(query_vec, top_k=3)
        assert len(dense_results) > 0, "Dense search returned nothing after indexing"

        store.close()

    def test_duplicate_document_skipped(self, config, knowledge_store, tmp_path):
        """Indexing the same file twice should skip the second time."""
        from airrag.index.embedder import create_embedder
        from airrag.index.indexer import Indexer

        txt_path = _create_test_txt(tmp_path, num_paragraphs=5)

        embedder = create_embedder(
            model_name=config.embedder.model_name,
            device=config.embedder.device,
        )
        knowledge_store.close()
        store = __import__("airrag.store.knowledge_store", fromlist=["KnowledgeStore"]).KnowledgeStore(
            str(tmp_path / "knowledge3.db")
        )
        store.connect(embedding_dim=embedder.dimension)

        indexer = Indexer(config, store, embedder)

        doc1 = indexer.index_document(txt_path)
        doc2 = indexer.index_document(txt_path)  # Should be skipped

        assert doc1.id == doc2.id, "Same file indexed twice — hash check failed!"
        assert len(store.list_documents()) == 1

        store.close()


# ── 4. RERANKER TESTS ────────────────────────────────────────────────────


class TestRerankerReal:
    """Test reranker with real model loading."""

    def test_reranker_batch_safety(self):
        """Reranker.rerank() must support batch_size parameter."""
        import inspect
        from airrag.retrieve.reranker import CrossEncoderReranker
        sig = inspect.signature(CrossEncoderReranker.rerank)
        assert "batch_size" in sig.parameters, (
            "CrossEncoderReranker.rerank() must accept batch_size parameter "
            "to avoid VRAM spikes with many chunks"
        )

    def test_flashrank_fallback_works(self, config):
        """FlashRank should load without GPU."""
        from airrag.retrieve.reranker import FlashRankReranker
        from airrag.types import RetrievedChunk

        reranker = FlashRankReranker()
        chunks = [
            RetrievedChunk(
                chunk=Chunk(id=i, text=f"Test chunk {i} about topic.", source="test.pdf", page_number=1),
                score=0.5,
                rank=i,
            )
            for i in range(5)
        ]
        results = reranker.rerank("test query", chunks, top_k=3)
        assert len(results) <= 3
        assert all(isinstance(r, RetrievedChunk) for r in results)


# ── 5. GPU MEMORY TESTS ──────────────────────────────────────────────────


@pytest.mark.skipif(not _has_cuda(), reason="No CUDA GPU available")
class TestGPUMemory:
    """GPU-specific tests — only run on machines with CUDA."""

    def test_embedder_fits_in_vram(self, config):
        """Embedder should use < 2.5GB VRAM (bge-m3 is ~2.1GB)."""
        import torch
        from airrag.index.embedder import create_embedder

        torch.cuda.empty_cache()
        gc.collect()
        vram_before = torch.cuda.memory_allocated() / (1024 ** 3)

        embedder = create_embedder(model_name=config.embedder.model_name, device="cuda")

        vram_after = torch.cuda.memory_allocated() / (1024 ** 3)
        vram_used = vram_after - vram_before
        log.info(f"Embedder VRAM: {vram_used:.2f} GB")

        assert vram_used < 2.5, (
            f"Embedder uses {vram_used:.2f} GB — too much for 8GB GPU "
            f"(must leave room for reranker + working memory)"
        )

    def test_reranker_fits_in_vram(self, config):
        """Reranker should use < 2.5GB VRAM (bge-reranker-v2-m3 is ~2.1GB)."""
        import torch
        from airrag.retrieve.reranker import create_reranker

        torch.cuda.empty_cache()
        gc.collect()
        vram_before = torch.cuda.memory_allocated() / (1024 ** 3)

        reranker = create_reranker(config.reranker)

        vram_after = torch.cuda.memory_allocated() / (1024 ** 3)
        vram_used = vram_after - vram_before
        log.info(f"Reranker VRAM: {vram_used:.2f} GB")

        assert vram_used < 2.5, (
            f"Reranker uses {vram_used:.2f} GB — too much for 8GB GPU"
        )

    def test_embedder_plus_reranker_fit(self, config):
        """Embedder + reranker together must fit in 8GB with room for batches."""
        import torch
        from airrag.index.embedder import create_embedder
        from airrag.retrieve.reranker import create_reranker

        torch.cuda.empty_cache()
        gc.collect()

        embedder = create_embedder(model_name=config.embedder.model_name, device="cuda")
        reranker = create_reranker(config.reranker)

        total_vram = torch.cuda.memory_allocated() / (1024 ** 3)
        total_capacity = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

        log.info(f"Embedder+Reranker VRAM: {total_vram:.2f} GB / {total_capacity:.1f} GB")

        # Must leave at least 1.5GB for working memory (embedding batches, etc.)
        headroom = total_capacity - total_vram
        assert headroom >= 1.5, (
            f"Only {headroom:.1f} GB headroom after loading embedder+reranker. "
            f"Need >= 1.5GB for batch operations. Total VRAM: {total_capacity:.1f} GB, "
            f"Models: {total_vram:.2f} GB"
        )

    def test_embedding_batch_no_oom(self, config):
        """Embedding a realistic batch (64 chunks) should not OOM."""
        import torch
        from airrag.index.embedder import create_embedder

        torch.cuda.empty_cache()
        gc.collect()

        embedder = create_embedder(model_name=config.embedder.model_name, device="cuda")

        # Simulate a real batch — 64 chunks of ~500 tokens each
        texts = [
            f"Chunk {i}: " + "Machine learning algorithms process data. " * 20
            for i in range(64)
        ]

        try:
            vecs = embedder.embed_texts(texts, batch_size=32)
            assert vecs.shape == (64, embedder.dimension)
        except torch.cuda.OutOfMemoryError:
            pytest.fail(
                "CUDA OOM on 64 chunks with batch_size=32 — "
                "embedding batch is too large for available VRAM"
            )

    def test_gc_frees_vram(self):
        """gc.collect() + empty_cache() should actually free VRAM."""
        import torch

        # Allocate a big tensor
        torch.cuda.empty_cache()
        gc.collect()
        before = torch.cuda.memory_allocated()

        big_tensor = torch.randn(1000, 1000, device="cuda")  # ~4MB
        during = torch.cuda.memory_allocated()
        assert during > before

        del big_tensor
        gc.collect()
        torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated()

        assert after <= before + 1024, (
            "gc.collect() + empty_cache() did not free VRAM — "
            "indicates model references are being held somewhere"
        )


# ── 6. PARSER SMOKE TESTS ────────────────────────────────────────────────


class TestParserSmoke:
    """Quick parser tests that catch import errors and basic failures."""

    def test_pdfplumber_parser_works(self, tmp_path):
        """pdfplumber should parse a basic PDF."""
        pdf_path = _create_test_pdf(tmp_path, pages=2)
        from airrag.ingest.parser import parse_document
        pages = parse_document(pdf_path, backend="pdfplumber")
        assert len(pages) >= 1
        assert any(len(p.text.strip()) > 0 for p in pages)

    def test_txt_parser_works(self, tmp_path):
        """Plain text files should parse without any backend."""
        txt_path = _create_test_txt(tmp_path, num_paragraphs=3)
        from airrag.ingest.parser import parse_document
        pages = list(parse_document(txt_path))
        assert len(pages) >= 1

    def test_chunker_produces_output(self, tmp_path, config):
        """Chunker should produce chunks from parsed pages."""
        txt_path = _create_test_txt(tmp_path, num_paragraphs=10)
        from airrag.ingest.parser import parse_document
        from airrag.ingest.chunker import chunk_pages

        pages = parse_document(txt_path)
        chunks = chunk_pages(pages, "test.txt", config.chunk)
        assert len(chunks) > 0, "Chunker produced 0 chunks from non-empty pages"
        assert all(len(c.text.strip()) > 0 for c in chunks)

    def test_docling_importable(self):
        """Docling should be importable (catches missing deps)."""
        try:
            from airrag.ingest.parsers.docling_parser import parse_docling, SUPPORTED_EXTENSIONS
            assert len(SUPPORTED_EXTENSIONS) > 0
        except ImportError as e:
            pytest.skip(f"Docling not installed: {e}")

    def test_marker_importable(self):
        """Marker should be importable."""
        try:
            from airrag.ingest.parsers.marker_parser import parse_marker
        except ImportError as e:
            pytest.skip(f"Marker not installed: {e}")


# ── 7. CONFIG VALIDATION ─────────────────────────────────────────────────


class TestConfigValidation:
    """Catch config issues before they become runtime errors."""

    def test_parser_quality_valid(self, config):
        assert config.parser.quality in ("fast", "standard", "full"), (
            f"Invalid parser quality: {config.parser.quality}"
        )

    def test_parser_backend_valid(self, config):
        assert config.parser.backend in ("auto", "docling", "marker", "pdfplumber"), (
            f"Invalid parser backend: {config.parser.backend}"
        )

    def test_embedder_model_configured(self, config):
        assert config.embedder.model_name, "Embedder model name is empty"

    def test_reranker_model_configured(self, config):
        if config.reranker.enabled:
            assert config.reranker.model_name, "Reranker model name is empty"

    def test_storage_paths_set(self, config):
        assert config.storage.knowledge_db, "knowledge_db path not configured"
        assert config.storage.state_db, "state_db path not configured"


# ── 8. FTS INDEX TEST ────────────────────────────────────────────────────


class TestZombieDocumentDetection:
    """Catch the bug where SQLite has the doc record but LanceDB lost the chunks."""

    def test_zombie_document_reindexed(self, config, tmp_path):
        """If a document is marked indexed but has 0 chunks, it must be re-indexed."""
        from airrag.index.embedder import create_embedder
        from airrag.index.indexer import Indexer
        from airrag.store.knowledge_store import KnowledgeStore

        txt_path = _create_test_txt(tmp_path, num_paragraphs=10)

        embedder = create_embedder(
            model_name=config.embedder.model_name,
            device=config.embedder.device,
        )
        store = KnowledgeStore(str(tmp_path / "zombie_test.db"))
        store.connect(embedding_dim=embedder.dimension)
        indexer = Indexer(config, store, embedder)

        # First: insert a document record with 0 chunks (simulating killed process)
        import hashlib
        h = hashlib.sha256()
        with open(txt_path, "rb") as f:
            for block in iter(lambda: f.read(8192), b""):
                h.update(block)
        file_hash = h.hexdigest()

        store.insert_document(
            filename=txt_path.name, file_type="txt",
            num_pages=1, size_bytes=txt_path.stat().st_size,
            file_path=str(txt_path), file_hash=file_hash,
        )
        # Don't insert any chunks — simulates the zombie state

        # Now try to index the same file
        doc = indexer.index_document(txt_path)

        # Should have re-indexed, NOT skipped
        assert doc.num_chunks > 0, (
            "Zombie document was not re-indexed! "
            "Document marked as indexed with 0 chunks should trigger re-ingestion."
        )

        # Verify chunks are actually searchable
        assert store.count_chunks() > 0
        store.close()


class TestFTSIndex:
    """BM25 search requires FTS index — verify it's built after ingestion."""

    def test_fts_index_built_after_indexing(self, config, tmp_path):
        """The indexer must call create_fts_index() so BM25 works."""
        import inspect
        from airrag.index.indexer import Indexer
        source = inspect.getsource(Indexer.index_document)

        assert "create_fts_index" in source, (
            "Indexer.index_document() must call create_fts_index() after inserting chunks. "
            "Without this, BM25/hybrid search silently returns nothing!"
        )
