"""PDF parser using Marker (marker-pdf).

Fast GPU-accelerated PDF to Markdown conversion with:
- Surya OCR (90+ languages, GPU-native)
- Table detection and Markdown export
- Equation → LaTeX conversion
- Code block preservation
- Chapter/heading detection from Markdown structure

Install: pip install marker-pdf
License: GPL v3
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterator

from airrag.ingest.parsers.pdf import ParsedPage

log = logging.getLogger(__name__)

# Heading regex for Markdown output (## Section Title)
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


def _get_converter():
    """Create a Marker PdfConverter with settings tuned for our use case."""
    import sys

    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict

    artifact_dict = create_model_dict()

    # On Windows, pdftext's ProcessPoolExecutor crashes without
    # if __name__ == '__main__' guard. Force single-process extraction.
    config = {}
    if sys.platform == "win32":
        config["pdftext_workers"] = 1

    converter = PdfConverter(artifact_dict=artifact_dict, config=config)
    return converter


def parse_marker(path: Path) -> Iterator[ParsedPage]:
    """Parse a PDF using Marker. Yields ParsedPage per page.

    Marker outputs full Markdown + page_stats metadata.
    We split the output back into per-page chunks using page metadata.
    """
    path = Path(path)

    log.info(f"Parsing PDF with Marker: {path.name}")

    converter = _get_converter()
    rendered = converter(str(path))

    # rendered.markdown = full Markdown text
    # rendered.metadata = dict with page_stats, table_of_contents, etc.
    markdown = rendered.markdown
    metadata = rendered.metadata

    if not markdown or not markdown.strip():
        log.warning(f"Marker returned empty output for {path.name}")
        return

    # Strategy: Use page_stats from metadata to determine page count,
    # then split Markdown into pages using page markers or heuristics.
    page_stats = metadata.get("page_stats", []) if metadata else []

    if page_stats:
        # Marker provides per-page stats — use page count from metadata
        total_pages = len(page_stats)
        yield from _split_by_page_markers(markdown, total_pages, metadata)
    else:
        # Fallback: yield entire document as single page
        chapter = _extract_first_heading(markdown)
        yield ParsedPage(page_number=1, text=markdown, chapter=chapter)


def _split_by_page_markers(
    markdown: str, total_pages: int, metadata: dict,
) -> Iterator[ParsedPage]:
    """Split Marker Markdown output into per-page ParsedPage objects.

    Marker doesn't embed explicit page markers in Markdown output.
    We split the content roughly by dividing it proportionally across pages,
    using headings as chapter boundaries.
    """
    if total_pages <= 1:
        chapter = _extract_first_heading(markdown)
        yield ParsedPage(page_number=1, text=markdown, chapter=chapter)
        return

    # Split on double newlines (paragraph boundaries) for natural breaks
    paragraphs = re.split(r"\n{2,}", markdown)
    paragraphs = [p for p in paragraphs if p.strip()]
    if not paragraphs:
        return

    # Distribute paragraphs evenly across pages using divmod
    n_paras = len(paragraphs)
    n_pages = min(total_pages, n_paras)  # can't have more pages than paragraphs
    base, extra = divmod(n_paras, n_pages)
    current_chapter = ""
    offset = 0

    for page_idx in range(n_pages):
        # First 'extra' pages get (base+1) paragraphs, rest get 'base'
        count = base + (1 if page_idx < extra else 0)
        page_text = "\n\n".join(paragraphs[offset : offset + count])
        offset += count

        if not page_text.strip():
            continue

        # Track chapters from headings
        heading = _extract_first_heading(page_text)
        if heading:
            current_chapter = heading

        yield ParsedPage(
            page_number=page_idx + 1,
            text=page_text,
            chapter=current_chapter,
        )


def _extract_first_heading(text: str) -> str:
    """Extract the first Markdown heading from text."""
    match = _HEADING_RE.search(text[:500])
    if match:
        return match.group(2).strip()
    return ""


def parse_marker_json(path: Path) -> Iterator[ParsedPage]:
    """Parse PDF using Marker's JSON output for precise per-page extraction.

    JSON output provides a block tree with page_id on each block,
    giving exact page boundaries.
    """
    import json

    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.renderers.json import JSONRenderer

    log.info(f"Parsing PDF with Marker (JSON mode): {path.name}")

    artifact_dict = create_model_dict()
    converter = PdfConverter(
        artifact_dict=artifact_dict,
        renderer=JSONRenderer,
    )
    rendered = converter(str(path))

    # JSON output: rendered.children is a list of page blocks
    children = rendered.children
    if not children:
        log.warning(f"Marker JSON returned no content for {path.name}")
        return

    current_chapter = ""

    for page_idx, page_block in enumerate(children):
        page_num = page_idx + 1
        page_text_parts = []

        # Recursively extract text from the block tree
        _collect_text(page_block, page_text_parts)

        page_text = "\n".join(page_text_parts)
        if not page_text.strip():
            continue

        # Track headings as chapters
        heading = _extract_first_heading(page_text)
        if heading:
            current_chapter = heading

        yield ParsedPage(
            page_number=page_num,
            text=page_text,
            chapter=current_chapter,
        )


def _collect_text(block: dict, parts: list[str]) -> None:
    """Recursively collect text from a Marker JSON block tree."""
    block_type = block.get("block_type", "")

    # Handle text content
    if "html" in block:
        # Strip HTML tags for plain text
        text = re.sub(r"<[^>]+>", "", block["html"]).strip()
        if text:
            if block_type in ("SectionHeader", "Title"):
                parts.append(f"## {text}")
            elif block_type == "Code":
                parts.append(f"```\n{text}\n```")
            elif block_type == "Table":
                parts.append(text)
            elif block_type == "Equation":
                parts.append(f"$$ {text} $$")
            elif block_type == "ListItem":
                parts.append(f"- {text}")
            elif block_type in ("PageHeader", "PageFooter"):
                pass  # Skip headers/footers
            else:
                parts.append(text)

    # Recurse into children
    for child in block.get("children", []):
        _collect_text(child, parts)


def count_pages_marker(path: Path) -> int:
    """Count PDF pages without full Marker conversion."""
    try:
        import pypdfium2
        pdf = pypdfium2.PdfDocument(str(path))
        count = len(pdf)
        pdf.close()
        return count
    except Exception:
        pass
    try:
        import pdfplumber
        with pdfplumber.open(str(path)) as pdf:
            return len(pdf.pages)
    except Exception:
        return 1
