"""Plain text parser."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from airrag.ingest.parsers.pdf import ParsedPage


def parse_text(path: Path) -> Iterator[ParsedPage]:
    """Parse plain text file. Yields a single 'page'."""
    text = path.read_text(encoding="utf-8", errors="replace")
    yield ParsedPage(page_number=1, text=text)
