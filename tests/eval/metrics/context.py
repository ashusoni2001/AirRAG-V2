"""Context assembly metrics.

Tracks what happens between retrieval and LLM generation:
- How many retrieved chunks actually make it into the LLM context?
- Does token budget trimming drop relevant chunks?

This addresses eval loophole #5: context truncation hiding retrieval failures.
A system can have great retrieval but still fail if the context builder
drops the relevant chunks due to token budget constraints.
"""

from __future__ import annotations

import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")


def context_utilization(
    retrieved_chunk_ids: list[int],
    context_chunk_ids: list[int],
) -> dict[str, float]:
    """Measure how many retrieved chunks survived context assembly.

    Args:
        retrieved_chunk_ids: Chunks returned by retriever/reranker.
        context_chunk_ids: Chunks actually included in LLM context.

    Returns:
        Dict with:
        - utilization: Fraction of retrieved chunks in context
        - retrieved_count: Number of retrieved chunks
        - context_count: Number of chunks in context
        - dropped_count: Number of chunks dropped
    """
    retrieved_set = set(retrieved_chunk_ids)
    context_set = set(context_chunk_ids)

    if not retrieved_set:
        return {
            "utilization": 0.0,
            "retrieved_count": 0.0,
            "context_count": float(len(context_set)),
            "dropped_count": 0.0,
        }

    survived = retrieved_set & context_set
    dropped = retrieved_set - context_set

    return {
        "utilization": len(survived) / len(retrieved_set),
        "retrieved_count": float(len(retrieved_set)),
        "context_count": float(len(context_set)),
        "dropped_count": float(len(dropped)),
    }


def relevant_chunk_survival(
    relevant_ids: set[int],
    retrieved_ids: list[int],
    context_ids: list[int],
) -> dict[str, float]:
    """Track whether RELEVANT chunks survive context assembly.

    This is the critical metric: did the chunks that actually answer
    the question make it into the LLM context?

    Args:
        relevant_ids: Ground truth relevant chunk IDs.
        retrieved_ids: Chunks returned by retriever.
        context_ids: Chunks in LLM context.

    Returns:
        Dict with:
        - relevant_retrieved: How many relevant chunks were retrieved
        - relevant_in_context: How many relevant chunks are in context
        - relevant_survival_rate: Fraction of retrieved-relevant that survived
        - relevant_lost: Count of relevant chunks dropped by context builder
    """
    if not relevant_ids:
        return {
            "relevant_retrieved": 0.0,
            "relevant_in_context": 0.0,
            "relevant_survival_rate": 1.0,
            "relevant_lost": 0.0,
        }

    retrieved_set = set(retrieved_ids)
    context_set = set(context_ids)

    relevant_retrieved = relevant_ids & retrieved_set
    relevant_in_context = relevant_ids & context_set
    relevant_lost = relevant_retrieved - context_set

    survival_rate = (
        len(relevant_in_context) / len(relevant_retrieved)
        if relevant_retrieved else 1.0
    )

    return {
        "relevant_retrieved": float(len(relevant_retrieved)),
        "relevant_in_context": float(len(relevant_in_context)),
        "relevant_survival_rate": survival_rate,
        "relevant_lost": float(len(relevant_lost)),
    }


def context_token_budget(
    context_text: str,
    max_tokens: int,
) -> dict[str, float]:
    """Measure token budget utilization of assembled context.

    Args:
        context_text: Full text sent to LLM as context.
        max_tokens: Maximum token budget for context.

    Returns:
        Dict with:
        - tokens_used: Actual token count of context
        - budget_utilization: Fraction of budget used
        - headroom: Remaining tokens
    """
    tokens_used = len(_ENC.encode(context_text)) if context_text else 0

    return {
        "tokens_used": float(tokens_used),
        "budget_utilization": tokens_used / max_tokens if max_tokens > 0 else 0.0,
        "headroom": float(max(0, max_tokens - tokens_used)),
    }
