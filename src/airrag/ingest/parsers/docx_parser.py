"""DOCX parser. Ported from OpenRAG."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from airrag.ingest.parsers.pdf import ParsedPage


def parse_docx(path: Path) -> Iterator[ParsedPage]:
    """Parse DOCX. Yields a single 'page' (DOCX has no page concept)."""
    from docx import Document as DocxDocument

    doc = DocxDocument(str(path))
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    yield ParsedPage(page_number=1, text=full_text)
