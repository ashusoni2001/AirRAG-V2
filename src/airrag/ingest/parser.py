"""Document parser dispatcher.

Supports four parser backends selectable by the user:
  - "auto": Smart routing — samples PDF pages, picks Docling or pdfplumber
  - "docling": Always use Docling (OCR enabled, tables, structure)
  - "pdfplumber": Always use pdfplumber (text-only, faster for simple PDFs)
  - "marker": Marker (GPU-accelerated, Surya OCR, tables, equations)

Non-PDF formats always route through structured parsers or Docling.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

from airrag.ingest.parsers.pdf import ParsedPage, count_pages_pdf

log = logging.getLogger(__name__)

# Threshold for auto mode: if >15% of sampled pages have tables/images, use Docling
_COMPLEX_THRESHOLD = 0.15


def _pdf_needs_docling(path: Path) -> bool:
    """Quick sample scan to decide if a PDF needs Docling's layout analysis.

    Samples 30 pages from start, middle, and end of the document.
    Checks for images and line patterns (table indicators).
    Takes 1-3 seconds for most PDFs.
    """
    try:
        import pdfplumber

        complex_count = 0
        sampled = 0

        with pdfplumber.open(str(path)) as pdf:
            total = len(pdf.pages)
            if total <= 5:
                return True

            indices = (
                list(range(min(10, total)))
                + list(range(total // 2, min(total // 2 + 10, total)))
                + list(range(max(0, total - 10), total))
            )
            indices = sorted(set(indices))

            for i in indices:
                page = pdf.pages[i]
                has_images = bool(page.images)
                has_lines = len(page.lines or []) > 5
                if has_images or has_lines:
                    complex_count += 1
                sampled += 1
                page.flush_cache()

        if sampled == 0:
            return False

        ratio = complex_count / sampled
        log.info(
            f"PDF scan: {complex_count}/{sampled} sampled pages have tables/images "
            f"({ratio:.0%}) → {'Docling' if ratio > _COMPLEX_THRESHOLD else 'pdfplumber'}"
        )
        return ratio > _COMPLEX_THRESHOLD

    except Exception as e:
        log.warning(f"PDF pre-scan failed: {e}, defaulting to Docling")
        return True


def _parse_pdf_docling(path: Path, quality: str = "standard") -> Iterator[ParsedPage]:
    """Parse PDF with Docling (OCR + tables + structure)."""
    from airrag.ingest.parsers.docling_parser import parse_docling
    log.info(f"Parsing PDF with Docling: {path.name} (quality={quality})")
    yield from parse_docling(path, quality=quality)


def _parse_pdf_pdfplumber(path: Path) -> Iterator[ParsedPage]:
    """Parse PDF with pdfplumber (text extraction only)."""
    from airrag.ingest.parsers.pdf import parse_pdf
    log.info(f"Parsing PDF with pdfplumber: {path.name}")
    yield from parse_pdf(path)


def _parse_pdf_marker(path: Path) -> Iterator[ParsedPage]:
    """Parse PDF with Marker (GPU-accelerated, Surya OCR, tables)."""
    from airrag.ingest.parsers.marker_parser import parse_marker
    log.info(f"Parsing PDF with Marker: {path.name}")
    yield from parse_marker(path)


def parse_document(
    path: Path, backend: str = "auto", quality: str = "standard",
) -> Iterator[ParsedPage]:
    """Parse any supported document.

    Args:
        path: Path to the document.
        backend: Parser backend — "auto", "docling", "pdfplumber", or "marker".
        quality: Docling quality level — "fast", "standard", or "full".
                 Only affects Docling backend. Ignored for pdfplumber/marker.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    # 1. Structured parsers first (JSON, XML, SQL, etc.) — always, regardless of backend
    from airrag.ingest.parsers.structured import STRUCTURED_PARSERS

    if suffix in STRUCTURED_PARSERS:
        log.info(f"Parsing with structured parser: {path.name}")
        yield from STRUCTURED_PARSERS[suffix](path)
        return

    # 2. PDFs: route based on backend choice
    if suffix == ".pdf":
        if backend == "pdfplumber":
            yield from _parse_pdf_pdfplumber(path)
            return

        if backend == "marker":
            try:
                yield from _parse_pdf_marker(path)
                return
            except ImportError:
                log.warning("marker-pdf not installed, falling back to pdfplumber")
                yield from _parse_pdf_pdfplumber(path)
                return
            except Exception as e:
                log.warning(f"Marker failed: {e}, falling back to pdfplumber")
                yield from _parse_pdf_pdfplumber(path)
                return

        if backend == "docling":
            try:
                yield from _parse_pdf_docling(path, quality=quality)
                return
            except Exception as e:
                log.warning(f"Docling failed: {e}, falling back to pdfplumber")
                yield from _parse_pdf_pdfplumber(path)
                return

        # backend == "auto": smart routing
        use_docling = False
        try:
            from airrag.ingest.parsers.docling_parser import is_docling_supported
            if is_docling_supported(path):
                use_docling = _pdf_needs_docling(path)
        except ImportError:
            pass

        if use_docling:
            try:
                yield from _parse_pdf_docling(path, quality=quality)
                return
            except Exception as e:
                log.warning(f"Docling failed: {e}, falling back to pdfplumber")

        yield from _parse_pdf_pdfplumber(path)
        return

    # 3. Non-PDF formats: Docling for rich documents (backend choice doesn't apply)
    try:
        from airrag.ingest.parsers.docling_parser import is_docling_supported, parse_docling

        if is_docling_supported(path):
            log.info(f"Parsing with Docling: {path.name}")
            yield from parse_docling(path, quality=quality)
            return
    except ImportError:
        log.debug("Docling not available, using legacy parsers")
    except Exception as e:
        log.warning(f"Docling failed for {path.name}: {e}, trying legacy parser")

    # 4. Legacy fallback
    if suffix in (".docx", ".doc"):
        from airrag.ingest.parsers.docx_parser import parse_docx
        yield from parse_docx(path)
    elif suffix == ".txt":
        from airrag.ingest.parsers.text import parse_text
        yield from parse_text(path)
    else:
        raise ValueError(
            f"Unsupported file type: {suffix}. "
            f"Supported: PDF, DOCX, PPTX, XLSX, CSV, HTML, MD, TXT, "
            f"PNG/JPG/TIFF, JSON, XML, SQL, INI, YAML, LOG"
        )


def count_pages(path: Path) -> int:
    """Count pages without full document conversion."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return count_pages_pdf(path)

    try:
        from airrag.ingest.parsers.docling_parser import (
            count_pages_docling,
            is_docling_supported,
        )

        if is_docling_supported(path):
            return count_pages_docling(path)
    except ImportError:
        pass

    return 1
