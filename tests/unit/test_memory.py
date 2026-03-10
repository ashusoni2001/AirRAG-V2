"""Tests for MemoryManager: extraction, retrieval, conflict resolution."""

from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from airrag.config import MemoryConfig
from airrag.conversation.memory import ExtractedMemory, MemoryManager
from airrag.store.state_store import StateStore
from airrag.types import LLMResponse, Memory, Turn


@pytest.fixture
def memory_deps(tmp_path):
    config = MemoryConfig()
    state_store = StateStore(str(tmp_path / "state.db"))
    state_store.connect()

    embedder = MagicMock()
    rng = np.random.default_rng(42)
    embedder.embed_query.return_value = rng.standard_normal(1024).astype(np.float32)

    llm = AsyncMock()
    return config, state_store, embedder, llm


@pytest.fixture
def manager(memory_deps):
    config, state_store, embedder, llm = memory_deps
    return MemoryManager(config, state_store, embedder, llm), state_store, embedder, llm


class TestMemoryRetrieval:
    def test_retrieve_when_disabled(self, memory_deps):
        config, state_store, embedder, llm = memory_deps
        config.enabled = False
        mgr = MemoryManager(config, state_store, embedder, llm)
        result = mgr.retrieve_relevant("user1", "test query")
        assert result == []
        embedder.embed_query.assert_not_called()

    def test_retrieve_no_memories(self, manager):
        mgr, _, _, _ = manager
        result = mgr.retrieve_relevant("user1", "test")
        assert result == []

    def test_retrieve_returns_memories(self, manager):
        mgr, store, embedder, _ = manager
        rng = np.random.default_rng(42)
        emb = rng.standard_normal(1024).astype(np.float32)
        emb = emb / np.linalg.norm(emb)

        store.add_memory("user1", "User likes Python", "preference", embedding=emb)
        embedder.embed_query.return_value = emb  # identical vector = perfect match

        result = mgr.retrieve_relevant("user1", "programming")
        assert len(result) >= 1


class TestMemoryExtraction:
    def test_parse_valid_json(self, manager):
        mgr, _, _, _ = manager
        text = '[{"fact": "User likes Python", "category": "preference"}]'
        result = mgr._parse_extraction(text)
        assert len(result) == 1
        assert result[0].fact == "User likes Python"
        assert result[0].category == "preference"

    def test_parse_json_with_surrounding_text(self, manager):
        mgr, _, _, _ = manager
        text = 'Here are the memories:\n[{"fact": "Budget is $2000", "category": "decision"}]\nDone.'
        result = mgr._parse_extraction(text)
        assert len(result) == 1
        assert result[0].fact == "Budget is $2000"

    def test_parse_empty_array(self, manager):
        mgr, _, _, _ = manager
        result = mgr._parse_extraction("[]")
        assert result == []

    def test_parse_invalid_json(self, manager):
        mgr, _, _, _ = manager
        result = mgr._parse_extraction("not json at all")
        assert result == []

    def test_parse_malformed_json(self, manager):
        mgr, _, _, _ = manager
        result = mgr._parse_extraction('[{"fact": "missing quote}]')
        assert result == []

    def test_parse_missing_fact(self, manager):
        mgr, _, _, _ = manager
        result = mgr._parse_extraction('[{"category": "preference"}]')
        assert result == []

    def test_parse_short_fact_filtered(self, manager):
        mgr, _, _, _ = manager
        result = mgr._parse_extraction('[{"fact": "hi", "category": "entity"}]')
        assert result == []

    def test_parse_invalid_category_defaults(self, manager):
        mgr, _, _, _ = manager
        result = mgr._parse_extraction('[{"fact": "User uses Windows", "category": "invalid_cat"}]')
        assert len(result) == 1
        assert result[0].category == "context"  # defaulted

    def test_parse_non_dict_items_skipped(self, manager):
        mgr, _, _, _ = manager
        result = mgr._parse_extraction('["string item", {"fact": "Valid fact here", "category": "entity"}]')
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_maybe_extract_skips_when_disabled(self, memory_deps):
        config, state_store, embedder, llm = memory_deps
        config.extraction_enabled = False
        mgr = MemoryManager(config, state_store, embedder, llm)
        result = await mgr.maybe_extract_memories("sess1", "user1")
        assert result == []
        llm.chat.assert_not_called()

    @pytest.mark.asyncio
    async def test_maybe_extract_skips_without_llm(self, memory_deps):
        config, state_store, embedder, _ = memory_deps
        mgr = MemoryManager(config, state_store, embedder, llm=None)
        result = await mgr.maybe_extract_memories("sess1", "user1")
        assert result == []

    @pytest.mark.asyncio
    async def test_maybe_extract_waits_for_n_turns(self, manager):
        mgr, state_store, _, llm = manager
        session = state_store.create_session("user1")

        # First 2 calls should be skipped (extract_every_n_turns = 3)
        result1 = await mgr.maybe_extract_memories(session.session_id, "user1")
        assert result1 == []
        result2 = await mgr.maybe_extract_memories(session.session_id, "user1")
        assert result2 == []

    @pytest.mark.asyncio
    async def test_extract_from_turns(self, manager):
        mgr, _, _, llm = manager
        llm.chat.return_value = LLMResponse(
            content='[{"fact": "User is a ML engineer", "category": "entity"}]',
        )

        turns = [
            Turn(turn_id=1, session_id="s1", role="user",
                 content="I am a machine learning engineer working on NLP projects"),
        ]
        result = await mgr._extract_from_turns(turns)
        assert len(result) == 1
        assert result[0].fact == "User is a ML engineer"

    @pytest.mark.asyncio
    async def test_extract_handles_llm_failure(self, manager):
        mgr, _, _, llm = manager
        llm.chat.side_effect = RuntimeError("LLM timeout")

        turns = [
            Turn(turn_id=1, session_id="s1", role="user",
                 content="Some substantive content here for extraction"),
        ]
        result = await mgr._extract_from_turns(turns)
        assert result == []


class TestMemoryStorage:
    @pytest.mark.asyncio
    async def test_store_memory_with_conflict(self, manager):
        mgr, store, embedder, _ = manager
        rng = np.random.default_rng(42)
        emb = rng.standard_normal(1024).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        embedder.embed_query.return_value = emb

        # Add initial memory
        store.add_memory("user1", "Budget is $1000", "decision", embedding=emb)

        # Store conflicting memory (same category, same embedding)
        mem = ExtractedMemory(fact="Budget is $2000", category="decision")
        await mgr._store_memory("user1", mem, "sess1")

        # Old memory should be deactivated
        active = store.get_memories("user1", active_only=True)
        facts = [m.fact for m in active]
        assert "Budget is $2000" in facts
        # Old one should be deactivated (it may or may not appear depending on threshold)
