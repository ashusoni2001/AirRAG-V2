"""Parsers for structured data formats not covered by Docling.

Handles: JSON, XML, INI/TOML/YAML, SQL, LOG files.
Converts structured data into readable text for chunking + embedding.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

from airrag.ingest.parsers.pdf import ParsedPage

log = logging.getLogger(__name__)


def parse_json(path: Path) -> Iterator[ParsedPage]:
    """Parse JSON file into readable text."""
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(text)
        # Pretty-print for readability
        formatted = json.dumps(data, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        formatted = text

    # Split large JSON into logical pages
    lines = formatted.split("\n")
    page_size = 200  # lines per page
    for i in range(0, len(lines), page_size):
        page_text = "\n".join(lines[i : i + page_size])
        if page_text.strip():
            yield ParsedPage(
                page_number=(i // page_size) + 1,
                text=page_text,
            )


def parse_xml(path: Path) -> Iterator[ParsedPage]:
    """Parse XML file into readable text."""
    import xml.etree.ElementTree as ET

    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        root = ET.fromstring(text)
        lines = _xml_to_text(root)
        full_text = "\n".join(lines)
    except ET.ParseError:
        full_text = text

    # Split into pages
    lines = full_text.split("\n")
    page_size = 200
    for i in range(0, len(lines), page_size):
        page_text = "\n".join(lines[i : i + page_size])
        if page_text.strip():
            yield ParsedPage(
                page_number=(i // page_size) + 1,
                text=page_text,
            )


def _xml_to_text(element, depth: int = 0) -> list[str]:
    """Convert XML element tree to readable text lines."""
    lines = []
    tag = element.tag.split("}")[-1] if "}" in element.tag else element.tag
    indent = "  " * depth

    # Element with attributes
    attrs = " ".join(f'{k}="{v}"' for k, v in element.attrib.items())
    header = f"{indent}{tag}" + (f" ({attrs})" if attrs else "")

    if element.text and element.text.strip():
        lines.append(f"{header}: {element.text.strip()}")
    else:
        lines.append(header)

    for child in element:
        lines.extend(_xml_to_text(child, depth + 1))
        if child.tail and child.tail.strip():
            lines.append(f"{indent}  {child.tail.strip()}")

    return lines


def parse_ini(path: Path) -> Iterator[ParsedPage]:
    """Parse INI/TOML/YAML config files."""
    text = path.read_text(encoding="utf-8", errors="replace")
    yield ParsedPage(page_number=1, text=text)


def parse_sql(path: Path) -> Iterator[ParsedPage]:
    """Parse SQL files. Splits by statement for better chunking."""
    text = path.read_text(encoding="utf-8", errors="replace")

    # Split by statement terminators, group into pages
    statements = text.split(";")
    page_text = ""
    page_num = 1
    for stmt in statements:
        stmt = stmt.strip()
        if not stmt:
            continue
        page_text += stmt + ";\n\n"
        # Yield a page every ~50 statements
        if page_text.count(";") >= 50:
            yield ParsedPage(page_number=page_num, text=page_text)
            page_text = ""
            page_num += 1

    if page_text.strip():
        yield ParsedPage(page_number=page_num, text=page_text)


def parse_log(path: Path) -> Iterator[ParsedPage]:
    """Parse log files. Splits into pages by line count."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.split("\n")
    page_size = 200
    for i in range(0, len(lines), page_size):
        page_text = "\n".join(lines[i : i + page_size])
        if page_text.strip():
            yield ParsedPage(
                page_number=(i // page_size) + 1,
                text=page_text,
            )


# Extension mapping for structured formats
STRUCTURED_PARSERS = {
    ".json": parse_json,
    ".xml": parse_xml,
    ".ini": parse_ini,
    ".toml": parse_ini,
    ".yaml": parse_ini,
    ".yml": parse_ini,
    ".sql": parse_sql,
    ".log": parse_log,
}
