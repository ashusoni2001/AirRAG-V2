"""Evaluation dataset loader and validator.

Loads curated evaluation questions from JSON, validates schema,
and provides typed access to ground truth data.

Dataset JSON schema:
{
  "metadata": { "version": str, "created": str, "source_documents": [str] },
  "questions": [
    {
      "id": str,                    # Unique identifier (e.g., "factual_001")
      "question": str,              # Natural language query
      "category": str,              # One of VALID_CATEGORIES
      "difficulty": str,            # "easy" | "medium" | "hard"
      "expected_chunk_ids": [int],  # Ground truth chunk IDs that answer this
      "expected_sources": [str],    # Source filenames (e.g., ["ml_book.pdf"])
      "expected_keywords": [str],   # Keywords expected in a correct answer
      "reference_answer": str,      # Gold standard answer text
      "is_answerable": bool         # False for unanswerable/adversarial questions
    }
  ]
}
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

VALID_CATEGORIES = frozenset({
    "factual",
    "multi_chunk",
    "table",
    "comparison",
    "negation",
    "unanswerable",
    "paraphrased",
    "adversarial",
})

VALID_DIFFICULTIES = frozenset({"easy", "medium", "hard"})

# Minimum questions per category for a valid evaluation dataset
MIN_PER_CATEGORY = {
    "factual": 8,
    "multi_chunk": 5,
    "table": 5,
    "comparison": 3,
    "negation": 3,
    "unanswerable": 5,
    "paraphrased": 5,
    "adversarial": 3,
}

MIN_TOTAL_QUESTIONS = 37


@dataclass(frozen=True, slots=True)
class EvalQuestion:
    """A single evaluation question with ground truth."""

    id: str
    question: str
    category: str
    difficulty: str
    expected_chunk_ids: tuple[int, ...]
    expected_sources: tuple[str, ...]
    expected_keywords: tuple[str, ...]
    reference_answer: str
    is_answerable: bool

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalQuestion:
        """Create from JSON dict with validation."""
        missing = {"id", "question", "category", "difficulty", "is_answerable"} - set(data.keys())
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        category = data["category"]
        if category not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category '{category}' for question '{data['id']}'. "
                f"Must be one of: {sorted(VALID_CATEGORIES)}"
            )

        difficulty = data["difficulty"]
        if difficulty not in VALID_DIFFICULTIES:
            raise ValueError(
                f"Invalid difficulty '{difficulty}' for question '{data['id']}'. "
                f"Must be one of: {sorted(VALID_DIFFICULTIES)}"
            )

        return cls(
            id=data["id"],
            question=data["question"],
            category=category,
            difficulty=difficulty,
            expected_chunk_ids=tuple(data.get("expected_chunk_ids", [])),
            expected_sources=tuple(data.get("expected_sources", [])),
            expected_keywords=tuple(k.lower() for k in data.get("expected_keywords", [])),
            reference_answer=data.get("reference_answer", ""),
            is_answerable=data["is_answerable"],
        )


@dataclass(frozen=True, slots=True)
class DatasetMetadata:
    """Metadata about the evaluation dataset."""

    version: str
    created: str
    source_documents: tuple[str, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetMetadata:
        return cls(
            version=data.get("version", "1.0"),
            created=data.get("created", ""),
            source_documents=tuple(data.get("source_documents", [])),
        )


@dataclass(slots=True)
class EvalDataset:
    """Complete evaluation dataset with questions and metadata."""

    metadata: DatasetMetadata
    questions: list[EvalQuestion] = field(default_factory=list)

    @property
    def answerable(self) -> list[EvalQuestion]:
        """Questions that have a valid answer in the corpus."""
        return [q for q in self.questions if q.is_answerable]

    @property
    def unanswerable(self) -> list[EvalQuestion]:
        """Questions that should NOT be answered from the corpus."""
        return [q for q in self.questions if not q.is_answerable]

    def by_category(self, category: str) -> list[EvalQuestion]:
        """Filter questions by category."""
        return [q for q in self.questions if q.category == category]

    def by_difficulty(self, difficulty: str) -> list[EvalQuestion]:
        """Filter questions by difficulty level."""
        return [q for q in self.questions if q.difficulty == difficulty]

    def category_counts(self) -> dict[str, int]:
        """Count questions per category."""
        counts: dict[str, int] = {}
        for q in self.questions:
            counts[q.category] = counts.get(q.category, 0) + 1
        return counts


def load_dataset(path: str | Path) -> EvalDataset:
    """Load and validate an evaluation dataset from JSON.

    Args:
        path: Path to the JSON dataset file.

    Returns:
        Validated EvalDataset.

    Raises:
        FileNotFoundError: If the dataset file doesn't exist.
        ValueError: If the dataset fails validation.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if "questions" not in raw:
        raise ValueError("Dataset must contain a 'questions' array")

    metadata = DatasetMetadata.from_dict(raw.get("metadata", {}))

    questions = []
    seen_ids: set[str] = set()
    for i, q_data in enumerate(raw["questions"]):
        try:
            q = EvalQuestion.from_dict(q_data)
        except (ValueError, KeyError) as e:
            raise ValueError(f"Question at index {i}: {e}") from e

        if q.id in seen_ids:
            raise ValueError(f"Duplicate question ID: '{q.id}'")
        seen_ids.add(q.id)

        questions.append(q)

    dataset = EvalDataset(metadata=metadata, questions=questions)

    log.info(
        f"Loaded eval dataset: {len(questions)} questions, "
        f"categories={dataset.category_counts()}"
    )
    return dataset


def validate_dataset_completeness(dataset: EvalDataset) -> list[str]:
    """Check if a dataset meets minimum requirements for reliable evaluation.

    Returns a list of warning messages. Empty list = fully valid.
    This is separate from load_dataset so partial datasets can still be loaded
    for development/debugging.
    """
    warnings: list[str] = []

    if len(dataset.questions) < MIN_TOTAL_QUESTIONS:
        warnings.append(
            f"Only {len(dataset.questions)} questions "
            f"(minimum {MIN_TOTAL_QUESTIONS} for reliable evaluation)"
        )

    counts = dataset.category_counts()
    for category, minimum in MIN_PER_CATEGORY.items():
        actual = counts.get(category, 0)
        if actual < minimum:
            warnings.append(
                f"Category '{category}': {actual}/{minimum} questions"
            )

    # Check that answerable questions have ground truth
    for q in dataset.answerable:
        if not q.expected_chunk_ids and not q.expected_keywords:
            warnings.append(
                f"Answerable question '{q.id}' has no expected_chunk_ids or expected_keywords"
            )

    # Check difficulty distribution (avoid easy dataset trap — loophole #7)
    difficulty_counts = {}
    for q in dataset.questions:
        difficulty_counts[q.difficulty] = difficulty_counts.get(q.difficulty, 0) + 1

    total = len(dataset.questions)
    if total > 0:
        easy_pct = difficulty_counts.get("easy", 0) / total
        if easy_pct > 0.5:
            warnings.append(
                f"Easy dataset trap: {easy_pct:.0%} of questions are 'easy' "
                f"(max 50% recommended)"
            )

        hard_count = difficulty_counts.get("hard", 0)
        if hard_count < 3 and total >= MIN_TOTAL_QUESTIONS:
            warnings.append(
                f"Only {hard_count} hard questions (minimum 3 recommended)"
            )

    return warnings
