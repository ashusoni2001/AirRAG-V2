"""Universal document parser using IBM Docling.

Supports: PDF, DOCX, PPTX, XLSX, HTML, CSV, Markdown, images, AsciiDoc, LaTeX.
Extracts structured elements: text, headings, tables, code, formulas, lists.
Tables are preserved as Markdown format for LLM consumption.

Uses pypdfium2 backend for PDFs (stable, no memory issues on Windows).
"""

from __future__ import annotations

import logging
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
    # Note: .xml and .json are handled by structured parsers instead
    # Docling's XML/JSON are specialized formats (JATS, Docling-native)
}

SUPPORTED_EXTENSIONS = set(_EXT_TO_FORMAT.keys())


def _get_converter():
    """Create a Docling DocumentConverter with optimized settings.

    Uses pypdfium2 backend instead of docling-parse C++ backend to avoid
    std::bad_alloc memory errors on Windows with large/complex PDFs.
    """
    from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pdf_opts = PdfPipelineOptions()
    pdf_opts.do_table_structure = True
    pdf_opts.do_ocr = True
    pdf_opts.do_chart_extraction = False
    pdf_opts.do_code_enrichment = False
    pdf_opts.do_formula_enrichment = False
    pdf_opts.do_picture_classification = False
    pdf_opts.do_picture_description = False
    pdf_opts.generate_page_images = False
    pdf_opts.generate_picture_images = False

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pdf_opts,
                backend=PyPdfiumDocumentBackend,
            ),
        }
    )
    return converter


def parse_docling(path: Path) -> Iterator[ParsedPage]:
    """Parse any supported document using Docling.

    Yields ParsedPage objects with structured content per page.
    Tables are exported as Markdown tables.
    Headings are preserved for chapter detection.
    """
    from docling_core.types.doc import DocItemLabel, TableItem, TextItem

    path = Path(path)
    suffix = path.suffix.lower()

    if suffix not in _EXT_TO_FORMAT:
        raise ValueError(
            f"Unsupported file type: {suffix}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    converter = _get_converter()
    result = converter.convert(str(path))
    doc = result.document

    # Group elements by page number
    pages: dict[int, list[str]] = {}
    chapters: dict[int, str] = {}
    current_chapter = ""

    for item, level in doc.iterate_items():
        # Get page number from provenance
        page_no = 1
        if hasattr(item, "prov") and item.prov:
            page_no = item.prov[0].page_no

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
        converter = _get_converter()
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
