"""Tests for KnowledgeStore: documents, chunks, LanceDB search."""

import numpy as np
import pytest

from airrag.store.knowledge_store import KnowledgeStore
from airrag.types import Chunk


@pytest.fixture
def store(tmp_path):
    """Connected KnowledgeStore with temporary database."""
    db_path = str(tmp_path / "knowledge.db")
    s = KnowledgeStore(db_path)
    s.connect(embedding_dim=1024)
    yield s
    s.close()


@pytest.fixture
def store_with_doc(store, sample_chunks, sample_embeddings):
    """KnowledgeStore with one document and 3 chunks indexed."""
    doc_id = store.insert_document(
        filename="test.pdf", file_type="pdf",
        num_pages=3, size_bytes=1000, file_hash="abc123",
    )
    chunk_ids = store.insert_chunks(doc_id, sample_chunks)
    store.insert_embeddings(chunk_ids, sample_embeddings)
    store.update_document_chunks(doc_id, len(sample_chunks))
    return store, doc_id, chunk_ids


class TestKnowledgeStoreConnection:
    def test_connect_creates_directories(self, tmp_path):
        db_path = str(tmp_path / "deep" / "nested" / "test.db")
        s = KnowledgeStore(db_path)
        s.connect(embedding_dim=1024)
        assert s.conn is not None
        s.close()

    def test_conn_raises_before_connect(self):
        s = KnowledgeStore("dummy.db")
        with pytest.raises(AssertionError):
            _ = s.conn

    def test_close(self, store):
        store.close()
        assert store._sqlite_conn is None


class TestDocumentOperations:
    def test_insert_document(self, store):
        doc_id = store.insert_document("test.pdf", "pdf", 10, 5000)
        assert doc_id > 0

    def test_list_documents(self, store):
        store.insert_document("doc1.pdf", "pdf", 5, 1000)
        store.insert_document("doc2.pdf", "pdf", 10, 2000)
        docs = store.list_documents()
        assert len(docs) == 2

    def test_list_documents_by_collection(self, store):
        store.insert_document("doc1.pdf", "pdf", 5, 1000, collection="coll_a")
        store.insert_document("doc2.pdf", "pdf", 10, 2000, collection="coll_b")
        docs_a = store.list_documents(collection="coll_a")
        assert len(docs_a) == 1
        assert docs_a[0].filename == "doc1.pdf"

    def test_get_document_by_hash(self, store):
        store.insert_document("test.pdf", "pdf", 5, 1000, file_hash="hash123")
        doc = store.get_document_by_hash("hash123")
        assert doc is not None
        assert doc.filename == "test.pdf"

    def test_get_document_by_hash_missing(self, store):
        assert store.get_document_by_hash("nonexistent") is None

    def test_delete_document(self, store):
        doc_id = store.insert_document("test.pdf", "pdf", 5, 1000)
        store.delete_document(doc_id)
        docs = store.list_documents()
        assert len(docs) == 0

    def test_list_collections(self, store):
        store.insert_document("d1.pdf", "pdf", 1, 100, collection="alpha")
        store.insert_document("d2.pdf", "pdf", 1, 100, collection="beta")
        store.insert_document("d3.pdf", "pdf", 1, 100, collection="alpha")
        collections = store.list_collections()
        assert sorted(collections) == ["alpha", "beta"]


class TestChunkOperations:
    def test_insert_and_retrieve_chunks(self, store_with_doc):
        store, doc_id, chunk_ids = store_with_doc
        assert len(chunk_ids) == 3

        # Retrieve individual chunk
        chunk = store.get_chunk(chunk_ids[0])
        assert chunk is not None
        assert "quick brown fox" in chunk.text

    def test_get_chunks_batch(self, store_with_doc):
        store, doc_id, chunk_ids = store_with_doc
        chunks = store.get_chunks(chunk_ids)
        assert len(chunks) == 3
        assert all(cid in chunks for cid in chunk_ids)

    def test_get_chunk_nonexistent(self, store):
        chunk = store.get_chunk(999999)
        assert chunk is None

    def test_get_chunks_empty_list(self, store):
        chunks = store.get_chunks([])
        assert chunks == {}

    def test_count_chunks(self, store_with_doc):
        store, _, _ = store_with_doc
        assert store.count_chunks() == 3

    def test_count_chunks_empty(self, store):
        assert store.count_chunks() == 0

    def test_chunks_table_none_before_insert(self, store):
        """Before any insert, _chunks_table is None."""
        assert store.get_chunk(1) is None
        assert store.get_chunks([1, 2]) == {}
        assert store.count_chunks() == 0


class TestSearchOperations:
    def test_dense_search(self, store_with_doc, sample_embeddings):
        store, _, _ = store_with_doc
        results = store.search_dense(sample_embeddings[0], top_k=3)
        assert len(results) >= 1
        # Results are (chunk_id, distance)
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)

    def test_dense_search_empty_store(self, store, sample_embedding):
        results = store.search_dense(sample_embedding)
        assert results == []

    def test_bm25_search_empty_store(self, store):
        results = store.search_bm25("test query")
        assert results == []

    def test_bm25_search_empty_query(self, store_with_doc):
        store, _, _ = store_with_doc
        results = store.search_bm25("")
        assert results == []

    def test_bm25_search_special_chars_only(self, store_with_doc):
        store, _, _ = store_with_doc
        results = store.search_bm25("!@#$%^&*()")
        assert results == []

    def test_hybrid_search_empty_store(self, store, sample_embedding):
        results = store.search_hybrid("test", sample_embedding)
        assert results == []

    def test_hybrid_search(self, store_with_doc, sample_embeddings):
        store, _, _ = store_with_doc
        # Create FTS index first
        store.create_fts_index()
        results = store.search_hybrid("machine learning", sample_embeddings[1])
        assert isinstance(results, list)


class TestCacheOperations:
    def test_store_and_retrieve_cache(self, store, sample_embedding):
        store.store_cached_response(
            sample_embedding, "test query", "cached response", model_id="test-model"
        )
        result = store.get_cached_response(sample_embedding, threshold=0.9, model_id="test-model")
        assert result == "cached response"

    def test_cache_miss_different_model(self, store, sample_embedding):
        store.store_cached_response(
            sample_embedding, "test query", "cached", model_id="model-a"
        )
        result = store.get_cached_response(sample_embedding, threshold=0.9, model_id="model-b")
        assert result is None

    def test_cache_miss_low_similarity(self, store, sample_embedding):
        store.store_cached_response(
            sample_embedding, "test query", "cached", model_id="test"
        )
        # Totally different vector
        diff_emb = -sample_embedding
        result = store.get_cached_response(diff_emb, threshold=0.9, model_id="test")
        assert result is None

    def test_clear_cache(self, store, sample_embedding):
        store.store_cached_response(sample_embedding, "q", "r", model_id="m")
        store.clear_cache()
        result = store.get_cached_response(sample_embedding, threshold=0.5, model_id="m")
        assert result is None

    def test_cache_eviction(self, store, sample_embedding):
        """Cache should evict old entries when exceeding max_entries."""
        for i in range(5):
            rng = np.random.default_rng(i)
            emb = rng.standard_normal(1024).astype(np.float32)
            store.store_cached_response(emb, f"q{i}", f"r{i}", model_id="m", max_entries=3)
        count = store.conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        assert count <= 3


class TestDropAll:
    def test_drop_all_clears_everything(self, store_with_doc):
        store, _, _ = store_with_doc
        assert len(store.list_documents()) > 0
        store.drop_all()
        assert len(store.list_documents()) == 0
        assert store.count_chunks() == 0
