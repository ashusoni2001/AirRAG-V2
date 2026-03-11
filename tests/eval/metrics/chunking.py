"""Chunking quality metrics.

Evaluates chunk quality independently from retrieval:
- Size distribution (token counts, variance, outliers)
- Text coverage (how much source text is represented in chunks)
- Boundary quality (mid-sentence splits, broken structures)

All metrics are pure functions operating on chunk text lists.
Token counting uses tiktoken cl100k_base for consistency with the chunker.
"""

from __future__ import annotations

import math
import re
import statistics
from typing import Sequence

import tiktoken

# Use the same tokenizer as the chunker for consistency
_ENC = tiktoken.get_encoding("cl100k_base")


def token_count(text: str) -> int:
    """Count tokens using cl100k_base (same as chunker)."""
    return len(_ENC.encode(text))


# ── Size Distribution Metrics ────────────────────────────────────────────


def size_distribution(
    chunks: Sequence[str],
    target_size: int = 512,
) -> dict[str, float]:
    """Analyze chunk size distribution in tokens.

    Args:
        chunks: List of chunk text strings.
        target_size: Configured target chunk size in tokens.

    Returns:
        Dict with keys:
        - mean: Mean token count across chunks
        - median: Median token count
        - std: Standard deviation
        - min: Minimum token count
        - max: Maximum token count
        - cv: Coefficient of variation (std/mean) — lower is more uniform
        - pct_undersized: Fraction of chunks under 25% of target
        - pct_oversized: Fraction of chunks over 150% of target
    """
    if not chunks:
        return {
            "mean": 0.0, "median": 0.0, "std": 0.0,
            "min": 0.0, "max": 0.0, "cv": 0.0,
            "pct_undersized": 0.0, "pct_oversized": 0.0,
        }

    sizes = [token_count(c) for c in chunks]
    n = len(sizes)
    mean = statistics.mean(sizes)
    std = statistics.stdev(sizes) if n > 1 else 0.0

    undersized_threshold = target_size * 0.25
    oversized_threshold = target_size * 1.5

    return {
        "mean": mean,
        "median": statistics.median(sizes),
        "std": std,
        "min": float(min(sizes)),
        "max": float(max(sizes)),
        "cv": std / mean if mean > 0 else 0.0,
        "pct_undersized": sum(1 for s in sizes if s < undersized_threshold) / n,
        "pct_oversized": sum(1 for s in sizes if s > oversized_threshold) / n,
    }


# ── Text Coverage Metrics ────────────────────────────────────────────────


def text_coverage(
    source_text: str,
    chunks: Sequence[str],
    normalize: bool = True,
) -> dict[str, float]:
    """Measure how much of the source text is represented in chunks.

    Uses character-level coverage (what fraction of source characters
    appear in at least one chunk). This detects dropped content.

    Args:
        source_text: Original document text.
        chunks: List of chunk text strings.
        normalize: If True, normalize whitespace before comparison.

    Returns:
        Dict with keys:
        - char_coverage: Fraction of source chars found in chunks [0, 1]
        - chunk_count: Number of chunks
        - source_chars: Character count of source
        - chunk_chars_total: Total characters across all chunks
        - duplication_ratio: Total chunk chars / source chars (>1.0 = overlap)
    """
    if not source_text or not chunks:
        return {
            "char_coverage": 0.0, "chunk_count": len(chunks),
            "source_chars": len(source_text), "chunk_chars_total": 0,
            "duplication_ratio": 0.0,
        }

    if normalize:
        source_text = _normalize_ws(source_text)
        chunks = [_normalize_ws(c) for c in chunks]

    # Build set of covered character positions using substring matching
    source_len = len(source_text)
    covered = bytearray(source_len)  # 0 = not covered, 1 = covered

    for chunk in chunks:
        # Find all occurrences of the chunk in the source
        start = 0
        while True:
            pos = source_text.find(chunk, start)
            if pos == -1:
                break
            for i in range(pos, min(pos + len(chunk), source_len)):
                covered[i] = 1
            start = pos + 1
            break  # Take first match only (greedy would over-count)

    covered_count = sum(covered)
    chunk_chars_total = sum(len(c) for c in chunks)

    return {
        "char_coverage": covered_count / source_len if source_len > 0 else 0.0,
        "chunk_count": len(chunks),
        "source_chars": source_len,
        "chunk_chars_total": chunk_chars_total,
        "duplication_ratio": chunk_chars_total / source_len if source_len > 0 else 0.0,
    }


# ── Boundary Quality Metrics ────────────────────────────────────────────

# Sentence-ending patterns
_SENTENCE_END_RE = re.compile(r"[.!?]\s*$")

# Mid-sentence indicators at chunk boundaries
_MID_SENTENCE_START_RE = re.compile(r"^[a-z]")  # Chunk starts with lowercase
_MID_SENTENCE_END_RE = re.compile(r"[a-z,;]\s*$")  # Chunk ends mid-clause


def boundary_quality(chunks: Sequence[str]) -> dict[str, float]:
    """Evaluate quality of chunk boundary placement.

    Good boundaries: sentence endings, paragraph breaks, heading starts.
    Bad boundaries: mid-sentence splits, broken tables, orphaned punctuation.

    Args:
        chunks: List of chunk text strings.

    Returns:
        Dict with keys:
        - clean_end_rate: Fraction of chunks ending at sentence boundary
        - mid_sentence_start_rate: Fraction starting with lowercase (mid-sentence)
        - avg_sentences_per_chunk: Mean sentences per chunk
    """
    if not chunks:
        return {
            "clean_end_rate": 0.0,
            "mid_sentence_start_rate": 0.0,
            "avg_sentences_per_chunk": 0.0,
        }

    n = len(chunks)
    clean_ends = 0
    mid_sentence_starts = 0
    total_sentences = 0

    for chunk in chunks:
        text = chunk.strip()
        if not text:
            continue

        # Clean end?
        if _SENTENCE_END_RE.search(text):
            clean_ends += 1

        # Mid-sentence start? (skip first chunk — it naturally starts fresh)
        if _MID_SENTENCE_START_RE.match(text):
            mid_sentence_starts += 1

        # Count sentences (rough: split on sentence-ending punctuation)
        sentences = re.split(r"[.!?]+\s+", text)
        total_sentences += max(1, len([s for s in sentences if s.strip()]))

    return {
        "clean_end_rate": clean_ends / n,
        "mid_sentence_start_rate": mid_sentence_starts / n,
        "avg_sentences_per_chunk": total_sentences / n,
    }


# ── Composite Score ──────────────────────────────────────────────────────


def compute_all_chunking_metrics(
    chunks: Sequence[str],
    source_text: str = "",
    target_size: int = 512,
) -> dict[str, float]:
    """Compute all chunking metrics in one call.

    Args:
        chunks: List of chunk text strings.
        source_text: Original document text (optional, for coverage).
        target_size: Target chunk size in tokens.

    Returns:
        Combined dict of all chunking metrics.
    """
    result: dict[str, float] = {}

    size_metrics = size_distribution(chunks, target_size)
    result.update({f"size_{k}": v for k, v in size_metrics.items()})

    boundary_metrics = boundary_quality(chunks)
    result.update({f"boundary_{k}": v for k, v in boundary_metrics.items()})

    if source_text:
        coverage_metrics = text_coverage(source_text, chunks)
        result.update({f"coverage_{k}": v for k, v in coverage_metrics.items()})

    return result


# ── Helpers ──────────────────────────────────────────────────────────────


def _normalize_ws(text: str) -> str:
    """Collapse whitespace runs to single space."""
    return re.sub(r"\s+", " ", text).strip()
