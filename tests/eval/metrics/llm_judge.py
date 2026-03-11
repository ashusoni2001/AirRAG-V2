"""LLM-as-judge evaluation metrics.

Uses RAGAS-published prompt patterns for faithfulness and answer relevance
evaluation. Designed to work with our local LLMClient (any backend).

This is OPTIONAL — requires a working LLM to run. Other metrics work
without LLM access.

Anti-bias guardrail: We use RAGAS published prompts (not custom ones)
to avoid biasing the judge toward our system's output style.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

log = logging.getLogger(__name__)


class LLMCallable(Protocol):
    """Protocol for LLM call interface — matches our LLMClient.generate()."""

    def __call__(self, prompt: str) -> str: ...


# ── RAGAS-style Faithfulness Prompt ──────────────────────────────────────

FAITHFULNESS_PROMPT = """Given the following context and answer, evaluate whether the answer is faithful to the context.

Context:
{context}

Answer:
{answer}

Instructions:
1. Identify each claim or statement in the answer.
2. For each claim, check if it can be verified from the context.
3. A claim is faithful if it is directly supported by or can be reasonably inferred from the context.
4. A claim is unfaithful if it contradicts the context or introduces information not present in the context.

Respond with a JSON object:
{{
  "claims": [
    {{"claim": "...", "verdict": "faithful" or "unfaithful", "reason": "..."}}
  ],
  "faithfulness_score": <float between 0 and 1, ratio of faithful claims>
}}

Respond ONLY with the JSON object, no other text."""


# ── RAGAS-style Answer Relevance Prompt ──────────────────────────────────

ANSWER_RELEVANCE_PROMPT = """Given the following question and answer, evaluate whether the answer is relevant to the question.

Question:
{question}

Answer:
{answer}

Instructions:
1. Does the answer address the question being asked?
2. Is the answer complete or does it miss key aspects of the question?
3. Does the answer contain extraneous information not asked for?

Respond with a JSON object:
{{
  "is_relevant": true or false,
  "completeness": <float between 0 and 1>,
  "conciseness": <float between 0 and 1>,
  "relevance_score": <float between 0 and 1>,
  "reason": "..."
}}

Respond ONLY with the JSON object, no other text."""


def evaluate_faithfulness(
    llm_call: LLMCallable,
    answer: str,
    context: str,
) -> dict[str, Any]:
    """Evaluate faithfulness of an answer to the provided context.

    Uses RAGAS-style decomposition: break answer into claims,
    verify each against context.

    Args:
        llm_call: Function that takes a prompt string and returns LLM response.
        answer: The generated answer to evaluate.
        context: The retrieval context that was provided to the LLM.

    Returns:
        Dict with faithfulness_score (float) and claim details.
        Returns {"faithfulness_score": -1.0, "error": "..."} on failure.
    """
    prompt = FAITHFULNESS_PROMPT.format(context=context, answer=answer)

    try:
        response = llm_call(prompt)
        parsed = _parse_json_response(response)

        if "faithfulness_score" not in parsed:
            # Try to compute from claims
            claims = parsed.get("claims", [])
            if claims:
                faithful_count = sum(
                    1 for c in claims if c.get("verdict") == "faithful"
                )
                parsed["faithfulness_score"] = faithful_count / len(claims)
            else:
                parsed["faithfulness_score"] = -1.0

        return parsed

    except Exception as e:
        log.warning(f"Faithfulness evaluation failed: {e}")
        return {"faithfulness_score": -1.0, "error": str(e)}


def evaluate_answer_relevance(
    llm_call: LLMCallable,
    question: str,
    answer: str,
) -> dict[str, Any]:
    """Evaluate relevance of an answer to the question.

    Args:
        llm_call: Function that takes a prompt string and returns LLM response.
        question: The original question.
        answer: The generated answer.

    Returns:
        Dict with relevance_score (float) and explanation.
        Returns {"relevance_score": -1.0, "error": "..."} on failure.
    """
    prompt = ANSWER_RELEVANCE_PROMPT.format(question=question, answer=answer)

    try:
        response = llm_call(prompt)
        parsed = _parse_json_response(response)

        if "relevance_score" not in parsed:
            parsed["relevance_score"] = -1.0

        return parsed

    except Exception as e:
        log.warning(f"Relevance evaluation failed: {e}")
        return {"relevance_score": -1.0, "error": str(e)}


def _parse_json_response(response: str) -> dict[str, Any]:
    """Extract JSON from LLM response, handling markdown code blocks."""
    # Strip markdown code fences if present
    response = response.strip()
    if response.startswith("```"):
        # Remove ```json and trailing ```
        response = re.sub(r"^```(?:json)?\s*\n?", "", response)
        response = re.sub(r"\n?```\s*$", "", response)

    return json.loads(response)
