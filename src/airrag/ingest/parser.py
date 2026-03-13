"""Document parser dispatcher.

Supports four parser backends selectable by the user:
  - "auto": Smart routing — samples PDF pages, picks Docling or pdfplumber
  - "docling": Always use Docling (OCR enabled, tables, structure)
  - "pdfplumber": Always use pdfplumber (text-only, faster for simple PDFs)
  - "marker": Marker (GPU-accelerated, Surya OCR, tables, equations)

Non-PDF formats always route through structured parsers or Docling.
Legacy Office formats (DOC, PPT, XLS, RTF, ODT/ODS/ODP) are converted to
modern equivalents via LibreOffice before parsing.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator

from airrag.ingest.parsers.pdf import ParsedPage, count_pages_pdf

log = logging.getLogger(__name__)

# Threshold for auto mode: if >15% of sampled pages have tables/images, use Docling
_COMPLEX_THRESHOLD = 0.15

# Legacy formats that need LibreOffice conversion before Docling can parse them
_LIBREOFFICE_CONVERSIONS: dict[str, str] = {
    # Legacy Office → modern Office
    ".doc": "docx",
    ".ppt": "pptx",
    ".xls": "xlsx",
    # OpenDocument → modern Office
    ".odt": "docx",
    ".ods": "xlsx",
    ".odp": "pptx",
    # Rich Text → DOCX
    ".rtf": "docx",
}


def _find_libreoffice() -> str | None:
    """Find LibreOffice executable on the system."""
    # Check PATH first
    for name in ("libreoffice", "soffice"):
        if shutil.which(name):
            return name

    # Common Windows install paths
    import platform
    if platform.system() == "Windows":
        for prog_dir in ("Program Files", "Program Files (x86)"):
            soffice = Path(f"C:/{prog_dir}/LibreOffice/program/soffice.exe")
            if soffice.exists():
                return str(soffice)

    return None


def _convert_with_libreoffice(path: Path, target_format: str) -> Path:
    """Convert a legacy document to a modern format using LibreOffice CLI.

    Args:
        path: Path to the input file (e.g., .doc, .ppt, .xls).
        target_format: Target format string (e.g., "docx", "pptx", "xlsx").

    Returns:
        Path to the converted file in a temporary directory.

    Raises:
        RuntimeError: If LibreOffice is not installed or conversion fails.
    """
    lo_bin = _find_libreoffice()
    if not lo_bin:
        raise RuntimeError(
            f"LibreOffice is required to parse {path.suffix} files. "
            "Install from https://www.libreoffice.org/download/ "
            "and ensure 'soffice' is on PATH."
        )

    outdir = tempfile.mkdtemp(prefix="airrag_convert_")
    cmd = [
        lo_bin,
        "--headless",
        "--convert-to", target_format,
        "--outdir", outdir,
        str(path),
    ]

    log.info(f"Converting {path.name} to .{target_format} via LibreOffice...")
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            stderr = result.stderr.strip()[:200]
            raise RuntimeError(
                f"LibreOffice conversion failed (exit {result.returncode}): {stderr}"
            )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"LibreOffice conversion timed out after 120s for {path.name}"
        )

    # Find the converted file
    expected_name = path.stem + "." + target_format
    converted = Path(outdir) / expected_name
    if not converted.exists():
        # LibreOffice may use slightly different naming — find any matching file
        candidates = list(Path(outdir).glob(f"*.{target_format}"))
        if not candidates:
            raise RuntimeError(
                f"LibreOffice conversion produced no output for {path.name}"
            )
        converted = candidates[0]

    log.info(f"Converted {path.name} → {converted.name}")
    return converted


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

    # 2. Legacy formats: convert to modern equivalents via LibreOffice, then re-enter
    if suffix in _LIBREOFFICE_CONVERSIONS:
        target_fmt = _LIBREOFFICE_CONVERSIONS[suffix]
        converted = _convert_with_libreoffice(path, target_fmt)
        try:
            yield from parse_document(converted, backend=backend, quality=quality)
        finally:
            # Clean up temp file and directory
            try:
                converted.unlink(missing_ok=True)
                converted.parent.rmdir()
            except OSError:
                pass
        return

    # 3. PDFs: route based on backend choice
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

    # 4. Non-PDF formats: Docling for rich documents (backend choice doesn't apply)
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

    # 5. Legacy fallback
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
            f"DOC, PPT, XLS, RTF, ODT, ODS, ODP, "
            f"PNG/JPG/TIFF/BMP/GIF/WebP, VTT, LaTeX, AsciiDoc, "
            f"WAV/MP3/M4A/AAC/OGG/FLAC, MP4/AVI/MOV/MKV, "
            f"JSON, XML, SQL, INI, YAML, LOG"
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
