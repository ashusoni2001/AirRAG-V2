"""Tests for document_lookup tool."""

import pytest

from airrag.auth.models import Role
from airrag.types import Document

# Lazy import to avoid pyarrow dependency in base env
from airrag.tools.document_lookup import _search_documents, _format_results


class FakeKnowledgeStore:
    """Minimal mock of KnowledgeStore for testing document search."""

    def __init__(self, docs: list[Document], paths: dict[str, str] | None = None):
        self._docs = docs
        self._paths = paths or {}

    def list_documents(self):
        return self._docs

    def get_document_path(self, filename: str) -> str | None:
        return self._paths.get(filename)


@pytest.fixture
def sample_docs():
    return [
        Document(id=1, filename="GST_Filing_2021.pdf", file_type="pdf", num_pages=10, num_chunks=25, size_bytes=1_500_000),
        Document(id=2, filename="GST_Filing_2022.pdf", file_type="pdf", num_pages=12, num_chunks=30, size_bytes=1_800_000),
        Document(id=3, filename="Rental_Agreement.docx", file_type="docx", num_pages=5, num_chunks=10, size_bytes=500_000),
        Document(id=4, filename="ML_Handbook.pdf", file_type="pdf", num_pages=564, num_chunks=800, size_bytes=25_000_000),
    ]


@pytest.fixture
def store(sample_docs):
    paths = {
        "GST_Filing_2021.pdf": "/data/documents/GST_Filing_2021.pdf",
        "GST_Filing_2022.pdf": "/data/documents/GST_Filing_2022.pdf",
        "Rental_Agreement.docx": "/data/documents/Rental_Agreement.docx",
    }
    return FakeKnowledgeStore(sample_docs, paths)


class TestSearchDocuments:
    def test_search_by_name(self, store):
        results = _search_documents(store, "GST")
        assert len(results) == 2
        assert all("GST" in r["filename"] for r in results)

    def test_search_by_year(self, store):
        results = _search_documents(store, "2021")
        assert len(results) == 1
        assert results[0]["filename"] == "GST_Filing_2021.pdf"

    def test_search_by_type_filter(self, store):
        results = _search_documents(store, "GST", file_type="pdf")
        assert len(results) == 2

    def test_search_type_filter_excludes(self, store):
        # "agreement" is a docx, searching with file_type="pdf" → no direct match
        # Fallback returns available PDFs (respects filter), not all docs
        results = _search_documents(store, "agreement", file_type="pdf")
        assert len(results) == 3  # 3 PDFs in the store, returned as fallback
        assert all(r.get("_fallback") for r in results)
        assert all(r["file_type"] == "pdf" for r in results)

    def test_search_no_match_returns_fallback(self, store):
        results = _search_documents(store, "nonexistent_document")
        # No exact match → returns all docs as fallback so user sees what's available
        assert len(results) > 0
        assert all(r.get("_fallback") for r in results)
        assert all(r["score"] == 0 for r in results)

    def test_search_case_insensitive(self, store):
        results = _search_documents(store, "gst filing")
        assert len(results) == 2

    def test_search_partial_match(self, store):
        results = _search_documents(store, "rental")
        assert len(results) == 1
        assert results[0]["filename"] == "Rental_Agreement.docx"

    def test_search_empty_store(self):
        store = FakeKnowledgeStore([])
        results = _search_documents(store, "anything")
        assert results == []

    def test_search_results_sorted_by_score(self, store):
        # "GST Filing 2021" should score higher for "GST 2021" than "GST 2022"
        results = _search_documents(store, "GST 2021")
        assert results[0]["filename"] == "GST_Filing_2021.pdf"


class TestFormatResults:
    def test_no_results(self):
        text = _format_results([], "admin", {})
        assert "No documents found" in text

    def test_admin_sees_download(self, tmp_path):
        # Create a real temp file so Path.exists() passes
        fake_file = tmp_path / "test.pdf"
        fake_file.write_text("fake pdf")
        results = [{
            "id": 1, "filename": "test.pdf", "file_type": "pdf",
            "num_pages": 10, "num_chunks": 25, "size_bytes": 1_000_000,
            "file_path": str(fake_file), "score": 2,
        }]
        text = _format_results(results, Role.ADMIN.value, {1: True})
        assert "test.pdf" in text
        assert "[DOWNLOAD:" in text

    def test_employee_without_permission(self):
        results = [{
            "id": 1, "filename": "test.pdf", "file_type": "pdf",
            "num_pages": 10, "num_chunks": 25, "size_bytes": 1_000_000,
            "file_path": "/data/documents/test.pdf", "score": 2,
        }]
        text = _format_results(results, Role.EMPLOYEE.value, {1: False})
        assert "permission" in text.lower()
        assert "file=" not in text

    def test_employee_with_permission(self, tmp_path):
        fake_file = tmp_path / "test.pdf"
        fake_file.write_text("fake pdf")
        results = [{
            "id": 1, "filename": "test.pdf", "file_type": "pdf",
            "num_pages": 10, "num_chunks": 25, "size_bytes": 1_000_000,
            "file_path": str(fake_file), "score": 2,
        }]
        text = _format_results(results, Role.EMPLOYEE.value, {1: True})
        assert "[DOWNLOAD:" in text

    def test_missing_file_shows_unavailable(self):
        results = [{
            "id": 1, "filename": "test.pdf", "file_type": "pdf",
            "num_pages": 10, "num_chunks": 25, "size_bytes": 1_000_000,
            "file_path": "/nonexistent/test.pdf", "score": 2,
        }]
        text = _format_results(results, Role.ADMIN.value, {1: True})
        assert "not available" in text.lower()
