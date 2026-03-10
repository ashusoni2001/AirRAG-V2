"""Citation tracking for RAG responses.

Tracks source documents, page numbers, and sections used in generating answers.
Formats citations for display in the UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from airrag.types import RetrievedChunk


@dataclass
class Citation:
    """A single citation referencing a source chunk."""
    index: int  # [1], [2], etc.
    source: str  # filename
    page_number: int | None = None
    chapter: str = ""
    chunk_type: str = "text"
    relevance: float = 0.0
    text_preview: str = ""  # first ~100 chars of the chunk

    def format_inline(self) -> str:
        """Format as inline citation marker: [1]"""
        return f"[{self.index}]"

    def format_reference(self) -> str:
        """Format as full reference entry."""
        parts = [f"[{self.index}] {self.source}"]
        if self.page_number:
            parts.append(f"p.{self.page_number}")
        if self.chapter:
            parts.append(f'"{self.chapter}"')
        if self.chunk_type != "text":
            parts.append(f"({self.chunk_type})")
        return " — ".join(parts)


@dataclass
class CitationSet:
    """Collection of citations for a RAG response."""
    citations: list[Citation] = field(default_factory=list)

    def add_from_chunks(self, chunks: list[RetrievedChunk]) -> None:
        """Create citations from retrieved chunks."""
        for i, rc in enumerate(chunks, 1):
            preview = rc.chunk.text[:100].replace("\n", " ")
            self.citations.append(Citation(
                index=i,
                source=rc.chunk.source,
                page_number=rc.chunk.page_number,
                chapter=rc.chunk.chapter,
                chunk_type=rc.chunk.chunk_type,
                relevance=rc.score,
                text_preview=preview,
            ))

    def format_references(self) -> str:
        """Format all citations as a references section."""
        if not self.citations:
            return ""
        lines = ["**Sources:**"]
        for c in self.citations:
            lines.append(f"  {c.format_reference()}")
        return "\n".join(lines)

    def format_context_with_citations(self, chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks with citation markers for LLM context.

        The LLM can reference chunks by [1], [2], etc. in its response.
        """
        self.add_from_chunks(chunks)
        parts = []
        for c in self.citations:
            chunk = chunks[c.index - 1]
            header = f"[{c.index}] Source: {c.source}"
            if c.page_number:
                header += f", Page {c.page_number}"
            if c.chapter:
                header += f", Section: {c.chapter}"
            parts.append(f"--- {header} ---\n{chunk.chunk.text}")
        return "\n\n".join(parts)
