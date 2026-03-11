"""Tests for dataset loader and validator."""

import json
import tempfile
from pathlib import Path

import pytest

from tests.eval.dataset import (
    EvalQuestion,
    EvalDataset,
    DatasetMetadata,
    load_dataset,
    validate_dataset_completeness,
    VALID_CATEGORIES,
)


def _make_question(id: str = "test_001", **overrides) -> dict:
    """Helper to build a valid question dict with overridable fields."""
    base = {
        "id": id,
        "question": "What is machine learning?",
        "category": "factual",
        "difficulty": "easy",
        "expected_chunk_ids": [10, 20],
        "expected_sources": ["ml_book.pdf"],
        "expected_keywords": ["machine", "learning"],
        "reference_answer": "Machine learning is a subset of AI.",
        "is_answerable": True,
    }
    base.update(overrides)
    return base


def _write_dataset(path: Path, questions: list[dict], metadata: dict | None = None) -> Path:
    """Write a dataset JSON file and return its path."""
    dataset = {
        "metadata": metadata or {"version": "1.0", "created": "2026-03-11", "source_documents": ["ml_book.pdf"]},
        "questions": questions,
    }
    file = path / "test_dataset.json"
    file.write_text(json.dumps(dataset), encoding="utf-8")
    return file


class TestEvalQuestion:
    def test_from_dict_valid(self):
        q = EvalQuestion.from_dict(_make_question())
        assert q.id == "test_001"
        assert q.category == "factual"
        assert q.expected_chunk_ids == (10, 20)
        assert q.expected_keywords == ("machine", "learning")
        assert q.is_answerable is True

    def test_from_dict_missing_required(self):
        with pytest.raises(ValueError, match="Missing required fields"):
            EvalQuestion.from_dict({"id": "x", "question": "q?"})

    def test_from_dict_invalid_category(self):
        with pytest.raises(ValueError, match="Invalid category"):
            EvalQuestion.from_dict(_make_question(category="invalid_cat"))

    def test_from_dict_invalid_difficulty(self):
        with pytest.raises(ValueError, match="Invalid difficulty"):
            EvalQuestion.from_dict(_make_question(difficulty="impossible"))

    def test_keywords_lowercased(self):
        q = EvalQuestion.from_dict(_make_question(expected_keywords=["Machine", "LEARNING"]))
        assert q.expected_keywords == ("machine", "learning")

    def test_frozen(self):
        q = EvalQuestion.from_dict(_make_question())
        with pytest.raises(AttributeError):
            q.id = "changed"  # type: ignore[misc]


class TestEvalDataset:
    def test_answerable_filter(self):
        ds = EvalDataset(
            metadata=DatasetMetadata("1.0", "", ()),
            questions=[
                EvalQuestion.from_dict(_make_question(id="a1", is_answerable=True)),
                EvalQuestion.from_dict(_make_question(id="a2", is_answerable=False, category="unanswerable")),
                EvalQuestion.from_dict(_make_question(id="a3", is_answerable=True)),
            ],
        )
        assert len(ds.answerable) == 2
        assert len(ds.unanswerable) == 1

    def test_by_category(self):
        ds = EvalDataset(
            metadata=DatasetMetadata("1.0", "", ()),
            questions=[
                EvalQuestion.from_dict(_make_question(id="f1", category="factual")),
                EvalQuestion.from_dict(_make_question(id="t1", category="table")),
                EvalQuestion.from_dict(_make_question(id="f2", category="factual")),
            ],
        )
        assert len(ds.by_category("factual")) == 2
        assert len(ds.by_category("table")) == 1
        assert len(ds.by_category("comparison")) == 0


class TestLoadDataset:
    def test_load_valid(self, tmp_path):
        questions = [_make_question(id=f"q_{i}") for i in range(3)]
        file = _write_dataset(tmp_path, questions)
        ds = load_dataset(file)
        assert len(ds.questions) == 3
        assert ds.metadata.version == "1.0"

    def test_load_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_dataset("/nonexistent/path.json")

    def test_load_duplicate_ids(self, tmp_path):
        questions = [_make_question(id="dupe"), _make_question(id="dupe")]
        file = _write_dataset(tmp_path, questions)
        with pytest.raises(ValueError, match="Duplicate question ID"):
            load_dataset(file)

    def test_load_invalid_question(self, tmp_path):
        questions = [{"id": "bad"}]  # Missing required fields
        file = _write_dataset(tmp_path, questions)
        with pytest.raises(ValueError, match="Question at index 0"):
            load_dataset(file)

    def test_load_no_questions_key(self, tmp_path):
        file = tmp_path / "bad.json"
        file.write_text(json.dumps({"metadata": {}}), encoding="utf-8")
        with pytest.raises(ValueError, match="must contain a 'questions' array"):
            load_dataset(file)


class TestValidateCompleteness:
    def _full_dataset(self) -> EvalDataset:
        """Build a dataset that passes all completeness checks."""
        questions = []
        qid = 0
        for cat, count in [
            ("factual", 8), ("multi_chunk", 5), ("table", 5),
            ("comparison", 3), ("negation", 3), ("unanswerable", 5),
            ("paraphrased", 5), ("adversarial", 3),
        ]:
            for i in range(count):
                is_answerable = cat != "unanswerable"
                difficulty = ["easy", "medium", "hard"][qid % 3]
                questions.append(EvalQuestion.from_dict(_make_question(
                    id=f"{cat}_{i}",
                    category=cat,
                    difficulty=difficulty,
                    is_answerable=is_answerable,
                    expected_chunk_ids=[qid] if is_answerable else [],
                    expected_keywords=["test"] if is_answerable else [],
                )))
                qid += 1
        return EvalDataset(metadata=DatasetMetadata("1.0", "", ()), questions=questions)

    def test_full_dataset_passes(self):
        ds = self._full_dataset()
        warnings = validate_dataset_completeness(ds)
        assert warnings == [], f"Unexpected warnings: {warnings}"

    def test_too_few_questions(self):
        ds = EvalDataset(
            metadata=DatasetMetadata("1.0", "", ()),
            questions=[EvalQuestion.from_dict(_make_question(id=f"q{i}")) for i in range(5)],
        )
        warnings = validate_dataset_completeness(ds)
        assert any("minimum" in w and "37" in w for w in warnings)

    def test_missing_ground_truth(self):
        q = EvalQuestion.from_dict(_make_question(
            expected_chunk_ids=[], expected_keywords=[], is_answerable=True,
        ))
        ds = EvalDataset(metadata=DatasetMetadata("1.0", "", ()), questions=[q])
        warnings = validate_dataset_completeness(ds)
        assert any("no expected_chunk_ids" in w for w in warnings)

    def test_easy_dataset_trap(self):
        questions = [
            EvalQuestion.from_dict(_make_question(id=f"e{i}", difficulty="easy"))
            for i in range(40)
        ]
        ds = EvalDataset(metadata=DatasetMetadata("1.0", "", ()), questions=questions)
        warnings = validate_dataset_completeness(ds)
        assert any("Easy dataset trap" in w for w in warnings)
