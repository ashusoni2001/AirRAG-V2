"""Generation quality metrics.

Evaluates the quality of LLM-generated answers against reference answers.
Uses established libraries where possible (anti-bias guardrail):
- ROUGE scores: rouge-score package (Google Research)
- Keyword presence: simple set intersection (trivially correct)
- Semantic similarity: cosine similarity using the same embedder
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
from rouge_score import rouge_scorer


def rouge_scores(
    generated: str,
    reference: str,
    rouge_types: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute ROUGE scores between generated and reference text.

    Uses Google's rouge-score package for correctness guarantee.

    Args:
        generated: LLM-generated answer.
        reference: Gold standard reference answer.
        rouge_types: Which ROUGE variants to compute.
            Default: ["rouge1", "rouge2", "rougeL"]

    Returns:
        Dict mapping rouge type to F1 score. E.g.:
        {"rouge1": 0.72, "rouge2": 0.45, "rougeL": 0.68}
    """
    if not generated or not reference:
        return {rt: 0.0 for rt in (rouge_types or ["rouge1", "rouge2", "rougeL"])}

    if rouge_types is None:
        rouge_types = ["rouge1", "rouge2", "rougeL"]

    scorer = rouge_scorer.RougeScorer(rouge_types, use_stemmer=True)
    scores = scorer.score(reference, generated)

    return {rt: scores[rt].fmeasure for rt in rouge_types}


def keyword_presence(
    generated: str,
    expected_keywords: Sequence[str],
) -> dict[str, float]:
    """Check what fraction of expected keywords appear in the generated answer.

    Case-insensitive matching. Keywords are expected to be lowercased
    in the dataset (enforced by EvalQuestion.from_dict).

    Args:
        generated: LLM-generated answer.
        expected_keywords: List of keywords that should appear.

    Returns:
        Dict with:
        - recall: Fraction of expected keywords found
        - found: Count of keywords found
        - total: Total expected keywords
        - missing: List of missing keywords (as string for serialization)
    """
    if not expected_keywords:
        return {"recall": 1.0, "found": 0.0, "total": 0.0, "missing": ""}

    gen_lower = generated.lower()
    found = []
    missing = []

    for kw in expected_keywords:
        if kw.lower() in gen_lower:
            found.append(kw)
        else:
            missing.append(kw)

    return {
        "recall": len(found) / len(expected_keywords),
        "found": float(len(found)),
        "total": float(len(expected_keywords)),
        "missing": ",".join(missing),
    }


def semantic_similarity(
    generated_embedding: np.ndarray,
    reference_embedding: np.ndarray,
) -> float:
    """Cosine similarity between generated and reference embeddings.

    Both embeddings should come from the same model (bge-m3).

    Args:
        generated_embedding: Embedding of the generated answer.
        reference_embedding: Embedding of the reference answer.

    Returns:
        Cosine similarity in [-1, 1]. Higher is better.
    """
    gen_norm = np.linalg.norm(generated_embedding)
    ref_norm = np.linalg.norm(reference_embedding)

    if gen_norm == 0 or ref_norm == 0:
        return 0.0

    return float(
        np.dot(generated_embedding, reference_embedding) / (gen_norm * ref_norm)
    )


def answer_length_ratio(generated: str, reference: str) -> float:
    """Ratio of generated answer length to reference length.

    Values near 1.0 indicate similar verbosity.
    Much > 1.0 suggests over-generation (hallucination risk).
    Much < 1.0 suggests under-generation (missing info).

    Returns ratio (generated_words / reference_words), or 0.0 if reference empty.
    """
    gen_words = len(generated.split())
    ref_words = len(reference.split())

    if ref_words == 0:
        return 0.0
    return gen_words / ref_words


def compute_all_generation_metrics(
    generated: str,
    reference: str,
    expected_keywords: Sequence[str] | None = None,
    generated_embedding: np.ndarray | None = None,
    reference_embedding: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute all generation metrics in one call.

    Args:
        generated: LLM-generated answer text.
        reference: Gold standard reference answer.
        expected_keywords: Optional keywords to check for.
        generated_embedding: Optional embedding of generated text.
        reference_embedding: Optional embedding of reference text.

    Returns:
        Combined dict of all generation metrics.
    """
    result: dict[str, float] = {}

    # ROUGE
    r = rouge_scores(generated, reference)
    result.update({f"rouge_{k}": v for k, v in r.items()})

    # Length ratio
    result["length_ratio"] = answer_length_ratio(generated, reference)

    # Keyword presence
    if expected_keywords:
        kp = keyword_presence(generated, expected_keywords)
        result["keyword_recall"] = kp["recall"]
        result["keywords_found"] = kp["found"]
        result["keywords_total"] = kp["total"]

    # Semantic similarity
    if generated_embedding is not None and reference_embedding is not None:
        result["semantic_similarity"] = semantic_similarity(
            generated_embedding, reference_embedding,
        )

    return result
