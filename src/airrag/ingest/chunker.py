"""Text chunking with LangChain RecursiveCharacterTextSplitter.

V2: Element-aware chunking — tables kept intact, code blocks preserved.
V3: Replaced semchunk with LangChain RCTS.
    - Token-based sizing via tiktoken (not character counting)
    - Proper sliding-window overlap
    - Recursive splitting at paragraph → sentence → word boundaries
    - Metadata prefixes stored separately, NOT embedded with text
"""

from __future__ import annotations

import logging
import re
from typing import Iterator

from langchain_text_splitters import RecursiveCharacterTextSplitter

from airrag.config import ChunkConfig
from airrag.ingest.parsers.pdf import ParsedPage
from airrag.types import Chunk

log = logging.getLogger(__name__)


def _create_splitter(config: ChunkConfig) -> RecursiveCharacterTextSplitter:
    """Create a token-aware text splitter.

    Uses tiktoken (cl100k_base) for accurate token counting.
    Falls back to character-based splitting if tiktoken unavailable.
    """
    try:
        return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        )
    except Exception as e:
        log.warning(f"tiktoken unavailable ({e}), falling back to character-based splitting")
        # Fallback: approximate 1 token ≈ 4 chars
        return RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size * 4,
            chunk_overlap=config.chunk_overlap * 4,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        )


# Regex to detect Markdown tables (lines starting with |)
_TABLE_RE = re.compile(
    r"(?:^|\n)((?:\|[^\n]+\|\n){2,})",
    re.MULTILINE,
)

# Regex to detect code blocks
_CODE_BLOCK_RE = re.compile(
    r"```[^\n]*\n(.*?)```",
    re.DOTALL,
)

# Minimum character length for extracted elements (tables/code)
_MIN_ELEMENT_CHARS = 30


def chunk_text(
    text: str, source: str, config: ChunkConfig, page_number: int | None = None,
) -> list[Chunk]:
    """Split standalone text into chunks using LangChain RCTS."""
    if len(text.strip()) < _MIN_ELEMENT_CHARS:
        return []

    splitter = _create_splitter(config)
    raw_chunks = splitter.split_text(text)

    chunks = []
    offset = 0
    for raw in raw_chunks:
        raw = raw.strip()
        if not raw:
            continue
        pos = text.find(raw, offset)
        if pos == -1:
            pos = offset
        chunks.append(Chunk(
            id=0, text=raw, source=source,
            char_offset=pos, page_number=page_number,
        ))
        offset = pos + len(raw)
    return chunks


def chunk_pages(
    pages: Iterator[ParsedPage], source: str, config: ChunkConfig,
) -> list[Chunk]:
    """Chunk a document page-by-page with element-aware splitting.

    - Tables are extracted as separate chunks (type="table")
    - Code blocks are extracted as separate chunks (type="code")
    - Remaining text is split with LangChain RCTS (token-aware, overlapping)
    - Page/chapter metadata stored in Chunk fields, NOT embedded in text
    """
    _SKIP_PATTERNS = re.compile(
        r"(?:^|\n)\s*(?:SYNOPSIS|TABLE OF CONTENTS|CONTENTS|INDEX)\b",
        re.IGNORECASE,
    )

    # Collect all pages
    page_data: list[ParsedPage] = []
    for page in pages:
        text = page.text.strip()
        if not text:
            continue
        if _SKIP_PATTERNS.search(text[:200]):
            continue
        page_data.append(page)

    if not page_data:
        return []

    all_chunks: list[Chunk] = []
    chapter_map: dict[int, str] = {}

    # Build chapter map
    for page in page_data:
        if page.chapter:
            chapter_map[page.page_number] = page.chapter

    # Process each page — extract tables/code, then accumulate remaining text
    text_buffer = ""
    text_page_boundaries: list[tuple[int, int]] = []

    total_pages = len(page_data)
    for i, page in enumerate(page_data):
        if (i + 1) % 50 == 0 or i == 0:
            log.info(f"Chunking: processed {i+1}/{total_pages} pages, {len(all_chunks)} chunks so far...")
        text = page.text
        page_num = page.page_number
        chapter = _find_chapter(page_num, chapter_map)

        # Extract tables as separate chunks
        remaining_text = text
        for match in _TABLE_RE.finditer(text):
            table_text = match.group(1).strip()
            if len(table_text) >= _MIN_ELEMENT_CHARS:
                all_chunks.append(Chunk(
                    id=0,
                    text=table_text,
                    source=source,
                    char_offset=match.start(),
                    page_number=page_num,
                    chapter=chapter,
                    chunk_type="table",
                ))
                # Remove table from text to avoid double-chunking
                remaining_text = remaining_text.replace(match.group(1), "\n", 1)

        # Extract code blocks as separate chunks
        for match in _CODE_BLOCK_RE.finditer(remaining_text):
            code_text = match.group(0).strip()
            if len(code_text) >= _MIN_ELEMENT_CHARS:
                all_chunks.append(Chunk(
                    id=0,
                    text=code_text,
                    source=source,
                    char_offset=match.start(),
                    page_number=page_num,
                    chapter=chapter,
                    chunk_type="code",
                ))
                remaining_text = remaining_text.replace(match.group(0), "\n", 1)

        # Accumulate remaining text for batch chunking
        remaining_text = remaining_text.strip()
        if remaining_text:
            text_page_boundaries.append((len(text_buffer), page_num))
            text_buffer += remaining_text + "\n"

    # Chunk accumulated text with LangChain RCTS (token-aware, overlapping)
    if text_buffer.strip():
        splitter = _create_splitter(config)
        raw_chunks = splitter.split_text(text_buffer)

        offset = 0
        for raw in raw_chunks:
            raw = raw.strip()
            if not raw:
                continue

            pos = text_buffer.find(raw, max(0, offset - 200))
            if pos == -1:
                pos = offset
            offset = pos + len(raw)

            page_num = _find_page_number(pos, text_page_boundaries)
            chapter = _find_chapter(page_num, chapter_map)

            all_chunks.append(Chunk(
                id=0, text=raw, source=source,
                char_offset=pos, page_number=page_num, chapter=chapter,
            ))

    log.info(f"Chunking complete: {total_pages} pages → {len(all_chunks)} chunks")
    return all_chunks


def _find_page_number(char_offset: int, boundaries: list[tuple[int, int]]) -> int:
    page_num = 1
    for boundary_offset, pn in boundaries:
        if boundary_offset > char_offset:
            break
        page_num = pn
    return page_num


def _find_chapter(page_num: int, chapter_map: dict[int, str]) -> str:
    if not chapter_map:
        return ""
    current = ""
    for pg in sorted(chapter_map.keys()):
        if pg > page_num:
            break
        current = chapter_map[pg]
    return current
