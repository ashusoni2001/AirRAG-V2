"""PDF parser with chapter detection via font-size heuristics.

V2: Single-pass parsing — chapter detection happens inline during text extraction.
No more double-scanning the entire PDF.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True, slots=True)
class ParsedPage:
    """A single page from a parsed document."""
    page_number: int
    text: str
    chapter: str = ""


_CHAPTER_RE = re.compile(
    r"^(?:CHAPTER|Chapter|PART|Part|BOOK|Book|VOLUME|Volume)"
    r"[\s.:—\-]+[\dIVXLCDMivxlcdm]+[.\s]*(.*)$",
    re.MULTILINE,
)


def parse_pdf(path: Path) -> Iterator[ParsedPage]:
    """Parse PDF in a single pass with inline chapter detection.

    Phase 1: Sample first 30 pages for body font size (fast).
    Phase 2: Stream all pages, extract text + detect chapters inline.
    """
    import pdfplumber

    # Phase 1: Quick font-size sampling (only first 30 pages)
    body_size = 0.0
    heading_threshold = 0.0

    with pdfplumber.open(str(path)) as pdf:
        size_counter: Counter[float] = Counter()
        for page in pdf.pages[:30]:
            try:
                for c in page.chars:
                    if c.get("text", "").strip():
                        size_counter[round(float(c.get("size", 0)), 1)] += 1
            except Exception:
                pass
            page.flush_cache()

        if size_counter:
            body_size = size_counter.most_common(1)[0][0]
            heading_threshold = body_size * 1.15

    # Phase 2: Single-pass extraction with inline chapter detection
    current_chapter = ""

    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages):
            page_num = i + 1
            text = page.extract_text() or ""

            # Inline chapter detection (only check top of page)
            chapter_found = False

            # Method 1: Font-size based (check first 5 lines only)
            if heading_threshold > 0:
                try:
                    lines_by_y: dict[float, list] = {}
                    for c in page.chars[:200]:  # Only first ~200 chars
                        y = round(float(c.get("top", 0)), 0)
                        lines_by_y.setdefault(y, []).append(c)

                    for y in sorted(lines_by_y.keys())[:3]:
                        line_chars = lines_by_y[y]
                        if not line_chars:
                            continue
                        avg_size = sum(float(c.get("size", 0)) for c in line_chars) / len(line_chars)
                        if avg_size >= heading_threshold:
                            heading = "".join(c.get("text", "") for c in line_chars).strip()
                            if heading and 2 < len(heading) < 100:
                                current_chapter = heading
                                chapter_found = True
                                break
                except Exception:
                    pass

            # Method 2: Regex fallback
            if not chapter_found:
                match = _CHAPTER_RE.search(text[:300])
                if match:
                    full_match = match.group(0).strip()
                    if len(full_match) < 100:
                        current_chapter = full_match

            page.flush_cache()
            yield ParsedPage(page_number=page_num, text=text, chapter=current_chapter)


def count_pages_pdf(path: Path) -> int:
    import pdfplumber
    with pdfplumber.open(str(path)) as pdf:
        return len(pdf.pages)
