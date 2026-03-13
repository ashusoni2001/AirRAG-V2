"""Universal document parser using IBM Docling.

Supports: PDF, DOCX, PPTX, XLSX, HTML, CSV, Markdown, images, AsciiDoc, LaTeX, VTT.
Extracts structured elements: text, headings, tables, code, formulas, lists.
Tables are preserved as Markdown format for LLM consumption.

Uses pypdfium2 backend for PDFs (stable, no memory issues on Windows).
GPU-accelerated with configurable quality levels:
  - fast:     text + basic tables, no OCR (fastest)
  - standard: text + tables + OCR (balanced, default)
  - full:     text + tables + OCR + image/chart description (best quality)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterator

from airrag.ingest.parsers.pdf import ParsedPage

log = logging.getLogger(__name__)

# Map file extensions to Docling InputFormat
_EXT_TO_FORMAT: dict[str, str] = {
    ".pdf": "PDF",
    ".docx": "DOCX",
    ".pptx": "PPTX",
    ".xlsx": "XLSX",
    ".html": "HTML",
    ".htm": "HTML",
    ".csv": "CSV",
    ".md": "MD",
    ".adoc": "ASCIIDOC",
    ".tex": "LATEX",
    ".png": "IMAGE",
    ".jpg": "IMAGE",
    ".jpeg": "IMAGE",
    ".tiff": "IMAGE",
    ".tif": "IMAGE",
    ".bmp": "IMAGE",
    ".gif": "IMAGE",
    ".webp": "IMAGE",
    ".vtt": "VTT",
    # Audio formats (requires docling[asr] extra + ffmpeg)
    ".wav": "AUDIO",
    ".mp3": "AUDIO",
    ".m4a": "AUDIO",
    ".aac": "AUDIO",
    ".ogg": "AUDIO",
    ".flac": "AUDIO",
    # Video formats (audio track extracted via ffmpeg, then ASR)
    ".mp4": "AUDIO",
    ".avi": "AUDIO",
    ".mov": "AUDIO",
    ".mkv": "AUDIO",
    # Note: .xml and .json are handled by structured parsers instead
    # Docling's XML/JSON are specialized formats (JATS, Docling-native)
}

SUPPORTED_EXTENSIONS = set(_EXT_TO_FORMAT.keys())


def _get_converter(quality: str = "standard"):
    """Create a Docling DocumentConverter with GPU-accelerated settings.

    Uses pypdfium2 backend instead of docling-parse C++ backend to avoid
    std::bad_alloc memory errors on Windows with large/complex PDFs.

    Quality levels:
      - "fast":     No OCR, basic table structure only. ~1-2 min for 800 pages.
      - "standard": OCR + table structure on GPU. ~3-5 min for 800 pages.
      - "full":     OCR + tables + image/chart description. ~5-10 min for 800 pages.
    """
    from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pdf_opts = PdfPipelineOptions()

    # ── GPU Acceleration (all quality levels) ─────────────────────────
    try:
        from docling.datamodel.accelerator_options import AcceleratorOptions

        # Check if flash-attn is available (RTX 30/40 series optimization)
        use_flash_attn = False
        try:
            import flash_attn  # noqa: F401
            use_flash_attn = True
        except ImportError:
            pass

        pdf_opts.accelerator_options = AcceleratorOptions(
            device="auto",          # auto-detect: CUDA → MPS → CPU
            num_threads=8,          # CPU threads for non-GPU ops
            cuda_use_flash_attention2=use_flash_attn,
        )
        log.info(
            f"Docling accelerator: device=auto, "
            f"flash_attn2={use_flash_attn}, threads=8"
        )
    except (ImportError, Exception) as e:
        log.warning(f"Could not set accelerator options: {e}")

    # ── Quality-dependent settings ────────────────────────────────────

    if quality == "fast":
        # Fastest: text extraction + basic table structure, no OCR
        pdf_opts.do_ocr = False
        pdf_opts.do_table_structure = True
        pdf_opts.do_chart_extraction = False
        pdf_opts.do_code_enrichment = False
        pdf_opts.do_formula_enrichment = False
        pdf_opts.do_picture_classification = False
        pdf_opts.do_picture_description = False
        pdf_opts.generate_page_images = False
        pdf_opts.generate_picture_images = False
        log.info("Docling quality=fast: tables only, no OCR")

    elif quality == "full":
        # Best quality: everything enabled including image descriptions
        pdf_opts.do_ocr = True
        pdf_opts.do_table_structure = True
        pdf_opts.do_chart_extraction = True
        pdf_opts.do_code_enrichment = True
        pdf_opts.do_formula_enrichment = True
        pdf_opts.do_picture_classification = True
        pdf_opts.do_picture_description = True
        pdf_opts.generate_page_images = False   # not needed for text output
        pdf_opts.generate_picture_images = True  # needed for picture description

        # Use RapidOCR for speed (ONNX-based, much faster than EasyOCR)
        try:
            from docling.datamodel.pipeline_options import RapidOcrOptions
            pdf_opts.ocr_options = RapidOcrOptions(
                backend="onnxruntime",
                lang=["en"],
            )
            log.info("Docling OCR: RapidOCR (onnxruntime)")
        except (ImportError, Exception) as e:
            log.warning(f"RapidOCR unavailable ({e}), using default OCR engine")

        log.info("Docling quality=full: OCR + tables + image/chart description")

    else:  # "standard" (default)
        # Balanced: OCR + tables, no image description
        # NOTE: do_code_enrichment and do_formula_enrichment load a full VLM
        # (CodeFormulaV2 transformer) that adds ~15-20 min on 1000-page docs.
        # Only enable in "full" mode where users expect the extra time.
        pdf_opts.do_ocr = True
        pdf_opts.do_table_structure = True
        pdf_opts.do_chart_extraction = False
        pdf_opts.do_code_enrichment = False
        pdf_opts.do_formula_enrichment = False
        pdf_opts.do_picture_classification = False
        pdf_opts.do_picture_description = False
        pdf_opts.generate_page_images = False
        pdf_opts.generate_picture_images = False

        # Use RapidOCR for speed
        try:
            from docling.datamodel.pipeline_options import RapidOcrOptions
            pdf_opts.ocr_options = RapidOcrOptions(
                backend="onnxruntime",
                lang=["en"],
            )
            log.info("Docling OCR: RapidOCR (onnxruntime)")
        except (ImportError, Exception) as e:
            log.warning(f"RapidOCR unavailable ({e}), using default OCR engine")

        log.info("Docling quality=standard: OCR + tables, no image description")

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pdf_opts,
                backend=PyPdfiumDocumentBackend,
            ),
        }
    )
    return converter


# Audio/video extensions that need the ASR pipeline
_AUDIO_EXTENSIONS = frozenset({
    ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac",
    ".mp4", ".avi", ".mov", ".mkv",
})


def _get_audio_converter():
    """Create a Docling DocumentConverter configured for audio/video ASR.

    Requires: pip install "docling[asr]" + ffmpeg on PATH.
    Uses Whisper for speech-to-text transcription.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter

    try:
        from docling.datamodel.pipeline_options import AudioPipelineOptions
        from docling.document_converter import AudioFormatOption
    except ImportError:
        raise ImportError(
            "Audio/video support requires the ASR extra. "
            "Install with: pip install \"docling[asr]\"\n"
            "Also ensure ffmpeg is on PATH for non-WAV formats."
        )

    import shutil
    if not shutil.which("ffmpeg"):
        log.warning(
            "ffmpeg not found on PATH. Audio conversion may fail "
            "for non-WAV formats (MP3, M4A, MP4, etc.). "
            "Install ffmpeg: https://ffmpeg.org/download.html"
        )

    audio_opts = AudioPipelineOptions()

    converter = DocumentConverter(
        format_options={
            InputFormat.AUDIO: AudioFormatOption(
                pipeline_options=audio_opts,
            ),
        }
    )
    return converter


def _parse_audio(path: Path) -> Iterator[ParsedPage]:
    """Parse audio/video files via Docling ASR (Whisper transcription).

    Transcription is split into segments of ~200 lines each, yielded as
    sequential "pages" for consistent downstream chunking.
    """
    import time as _time

    log.info(f"Docling ASR: transcribing {path.name}...")
    converter = _get_audio_converter()
    t0 = _time.perf_counter()
    result = converter.convert(str(path))
    elapsed = _time.perf_counter() - t0
    log.info(f"Docling ASR: transcription complete in {elapsed:.1f}s")

    doc = result.document
    full_text = doc.export_to_text()

    if not full_text.strip():
        log.warning(f"Docling ASR: no text transcribed from {path.name}")
        return

    # Split transcription into pages of ~200 lines for consistent chunking
    lines = full_text.split("\n")
    lines_per_page = 200
    page_no = 1
    for i in range(0, len(lines), lines_per_page):
        page_text = "\n".join(lines[i:i + lines_per_page])
        if page_text.strip():
            yield ParsedPage(page_number=page_no, text=page_text)
            page_no += 1


def parse_docling(path: Path, quality: str = "standard") -> Iterator[ParsedPage]:
    """Parse any supported document using Docling.

    Yields ParsedPage objects with structured content per page.
    Tables are exported as Markdown tables.
    Headings are preserved for chapter detection.
    Images (in 'full' mode) get text descriptions inserted inline.

    Args:
        path: Path to the document.
        quality: "fast" | "standard" | "full"
    """
    from docling_core.types.doc import DocItemLabel, TableItem, TextItem

    path = Path(path)
    suffix = path.suffix.lower()

    if suffix not in _EXT_TO_FORMAT:
        raise ValueError(
            f"Unsupported file type: {suffix}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    # Route audio/video to dedicated ASR pipeline
    if suffix in _AUDIO_EXTENSIONS:
        yield from _parse_audio(path)
        return

    log.info(f"Docling parsing {path.name} (quality={quality})")
    converter = _get_converter(quality)
    log.info(f"Docling: starting conversion of {path.name} (may take several minutes)...")
    t_convert = time.perf_counter()
    result = converter.convert(str(path))
    elapsed = time.perf_counter() - t_convert
    log.info(f"Docling: conversion complete in {elapsed:.1f}s")
    doc = result.document

    # Group elements by page number
    pages: dict[int, list[str]] = {}
    chapters: dict[int, str] = {}
    current_chapter = ""

    _last_logged_page = 0
    for item, level in doc.iterate_items():
        # Get page number from provenance
        page_no = 1
        if hasattr(item, "prov") and item.prov:
            page_no = item.prov[0].page_no

        if page_no >= _last_logged_page + 100:
            log.info(f"Docling: processing elements, page {page_no}...")
            _last_logged_page = page_no

        if page_no not in pages:
            pages[page_no] = []

        # Handle different element types
        if isinstance(item, TableItem):
            # Export table as Markdown
            md_table = item.export_to_markdown(doc)
            if md_table.strip():
                pages[page_no].append(f"\n{md_table}\n")

        elif isinstance(item, TextItem):
            text = item.text.strip()
            if not text:
                continue

            label = item.label

            # Track section headers as chapters
            if label in (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE):
                current_chapter = text
                chapters[page_no] = text
                pages[page_no].append(f"\n## {text}\n")
            elif label == DocItemLabel.CODE:
                pages[page_no].append(f"\n```\n{text}\n```\n")
            elif label == DocItemLabel.FORMULA:
                pages[page_no].append(f"\n$$\n{text}\n$$\n")
            elif label == DocItemLabel.CAPTION:
                pages[page_no].append(f"\n*{text}*\n")
            elif label == DocItemLabel.LIST_ITEM:
                pages[page_no].append(f"- {text}")
            elif label in (
                DocItemLabel.PAGE_HEADER,
                DocItemLabel.PAGE_FOOTER,
                DocItemLabel.DOCUMENT_INDEX,
            ):
                # Skip headers/footers/ToC
                continue
            else:
                pages[page_no].append(text)

        else:
            # Handle picture/figure items (quality=full generates descriptions)
            # Docling produces PictureItem with description text when enabled
            if hasattr(item, "caption") or hasattr(item, "description"):
                caption = ""
                if hasattr(item, "caption") and item.caption:
                    caption = str(item.caption).strip()
                description = ""
                if hasattr(item, "description") and item.description:
                    description = str(item.description).strip()

                if description or caption:
                    parts = ["[Figure"]
                    if caption:
                        parts.append(f": {caption}")
                    parts.append("]")
                    if description:
                        parts.append(f"\n{description}")
                    pages[page_no].append("\n" + "".join(parts) + "\n")

            # Handle chart items (quality=full extracts chart data)
            if hasattr(item, "data") and item.data:
                try:
                    data_str = str(item.data).strip()
                    if data_str:
                        pages[page_no].append(f"\n[Chart Data]\n{data_str}\n")
                except Exception:
                    pass

    if not pages:
        # Fallback: export entire doc as text
        full_text = doc.export_to_text()
        if full_text.strip():
            yield ParsedPage(page_number=1, text=full_text)
        return

    # Build chapter tracking
    current_chapter = ""
    for page_no in sorted(pages.keys()):
        if page_no in chapters:
            current_chapter = chapters[page_no]
        text = "\n".join(pages[page_no])
        if text.strip():
            yield ParsedPage(
                page_number=page_no,
                text=text,
                chapter=current_chapter,
            )


def convert_docling(path: Path, quality: str = "standard"):
    """Convert a document to a Docling DoclingDocument (structured representation).

    Returns the raw DoclingDocument object, preserving the full heading tree,
    element types, table structures, and provenance metadata. This is used
    by the HybridChunker for structure-aware chunking.

    Args:
        path: Path to the document.
        quality: "fast" | "standard" | "full"

    Returns:
        A docling_core DoclingDocument object.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix not in _EXT_TO_FORMAT:
        raise ValueError(
            f"Unsupported file type: {suffix}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    # Audio/video uses dedicated ASR converter
    if suffix in _AUDIO_EXTENSIONS:
        log.info(f"Docling ASR converting {path.name}")
        converter = _get_audio_converter()
    else:
        log.info(f"Docling converting {path.name} (quality={quality})")
        converter = _get_converter(quality)

    t_convert = time.perf_counter()
    result = converter.convert(str(path))
    elapsed = time.perf_counter() - t_convert
    log.info(f"Docling conversion complete in {elapsed:.1f}s")
    return result.document


def count_pages_docling(path: Path) -> int:
    """Count pages without full conversion."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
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
            pass
    # For other formats, estimate
    try:
        converter = _get_converter("fast")  # fast mode for counting
        result = converter.convert(str(path))
        doc = result.document
        max_page = 1
        for item, _ in doc.iterate_items():
            if hasattr(item, "prov") and item.prov:
                max_page = max(max_page, item.prov[0].page_no)
        return max_page
    except Exception:
        return 1


def is_docling_supported(path: Path) -> bool:
    """Check if a file can be parsed by Docling."""
    return path.suffix.lower() in _EXT_TO_FORMAT
