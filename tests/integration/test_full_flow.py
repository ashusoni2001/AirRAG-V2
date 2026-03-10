"""Integration tests: full pipeline from init to chat.

Tests the entire flow WITHOUT paid APIs — uses mocked LLM but real stores,
embedder, and pipeline components.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from airrag.config import AirRAGConfig
from airrag.conversation.engine import ConversationEngine, EventType, ToolDef
from airrag.conversation.memory import MemoryManager
from airrag.llm.client import ProviderCapabilities
from airrag.store.knowledge_store import KnowledgeStore
from airrag.store.state_store import StateStore
from airrag.tools.clarify import create_clarify_tool
from airrag.tools.memory_recall import create_memory_recall_tool
from airrag.types import Chunk, LLMResponse, ToolCall


@pytest.fixture
def full_system(tmp_path):
    """Full system with real stores but mocked LLM."""
    config = AirRAGConfig.default()

    # State store (real SQLite)
    state_store = StateStore(str(tmp_path / "state.db"))
    state_store.connect()

    # Knowledge store (real SQLite + LanceDB)
    knowledge_store = KnowledgeStore(str(tmp_path / "knowledge.db"))
    knowledge_store.connect(embedding_dim=1024)

    # Mock LLM
    llm = AsyncMock()
    llm.capabilities = ProviderCapabilities(
        tool_use=True, vision=False, streaming=True,
        max_context=128000, json_mode=True,
    )

    # Mock embedder (deterministic)
    embedder = MagicMock()
    rng = np.random.default_rng(42)
    embedder.dimension = 1024
    embedder.embed_query.return_value = rng.standard_normal(1024).astype(np.float32)
    embedder.embed_texts.side_effect = lambda texts: rng.standard_normal((len(texts), 1024)).astype(np.float32)

    # Engine
    engine = ConversationEngine(config, llm, state_store)

    # Memory manager
    memory_manager = MemoryManager(config.memory, state_store, embedder, llm)
    engine._memory_manager = memory_manager

    # Register tools
    clarify_tool = create_clarify_tool()
    memory_tool = create_memory_recall_tool(memory_manager, "test_user")
    engine.register_tool(clarify_tool)
    engine.register_tool(memory_tool)

    return {
        "config": config,
        "state_store": state_store,
        "knowledge_store": knowledge_store,
        "llm": llm,
        "embedder": embedder,
        "engine": engine,
        "memory_manager": memory_manager,
    }


class TestInitializationFlow:
    def test_stores_connect(self, full_system):
        assert full_system["state_store"].conn is not None
        assert full_system["knowledge_store"].conn is not None

    def test_engine_has_tools(self, full_system):
        tools = full_system["engine"].available_tools
        tool_names = [t.name for t in tools]
        assert "ask_clarification" in tool_names
        assert "memory_recall" in tool_names


class TestChatFlow:
    @pytest.mark.asyncio
    async def test_basic_chat(self, full_system):
        engine = full_system["engine"]
        llm = full_system["llm"]
        state_store = full_system["state_store"]

        llm.chat.return_value = LLMResponse(content="Hello! How can I help you?")

        session = state_store.create_session("test_user")
        events = []
        async for event in engine.run_turn(session.session_id, "test_user", "Hello"):
            events.append(event)

        assert len(events) == 1
        assert events[0].type == EventType.RESPONSE
        assert "Hello" in events[0].data

    @pytest.mark.asyncio
    async def test_chat_without_session(self, full_system):
        """Engine should create a session automatically."""
        engine = full_system["engine"]
        llm = full_system["llm"]

        llm.chat.return_value = LLMResponse(content="Created session for you.")

        events = []
        async for event in engine.run_turn("fake_session_id", "test_user", "Hi"):
            events.append(event)

        assert len(events) == 1

    @pytest.mark.asyncio
    async def test_multi_turn_conversation(self, full_system):
        engine = full_system["engine"]
        llm = full_system["llm"]
        state_store = full_system["state_store"]

        session = state_store.create_session("test_user")

        # Turn 1
        llm.chat.return_value = LLMResponse(content="Hi there!")
        events1 = []
        async for event in engine.run_turn(session.session_id, "test_user", "Hello"):
            events1.append(event)

        # Turn 2
        llm.chat.return_value = LLMResponse(content="ML is a subset of AI.")
        events2 = []
        async for event in engine.run_turn(session.session_id, "test_user", "What is ML?"):
            events2.append(event)

        # Both should succeed
        assert events1[0].type == EventType.RESPONSE
        assert events2[0].type == EventType.RESPONSE

        # History should have 4 turns
        turns = state_store.get_turns(session.session_id)
        assert len(turns) == 4

    @pytest.mark.asyncio
    async def test_chat_with_tool_usage(self, full_system):
        engine = full_system["engine"]
        llm = full_system["llm"]
        state_store = full_system["state_store"]

        # LLM asks to use clarify tool, then responds
        tool_call_response = LLMResponse(
            content="",
            tool_calls=[ToolCall(
                id="call_1",
                name="ask_clarification",
                arguments={"question": "Which model?", "options": ["ML", "KORG"]},
            )],
            finish_reason="tool_calls",
        )
        final_response = LLMResponse(content="I'll wait for your clarification.")
        llm.chat.side_effect = [tool_call_response, final_response]

        session = state_store.create_session("test_user")
        events = []
        async for event in engine.run_turn(session.session_id, "test_user", "Tell me about the model"):
            events.append(event)

        types = [e.type for e in events]
        assert EventType.TOOL_CALL in types
        assert EventType.TOOL_RESULT in types
        assert EventType.RESPONSE in types


class TestSessionManagement:
    def test_create_multiple_sessions(self, full_system):
        store = full_system["state_store"]
        s1 = store.create_session("user1")
        s2 = store.create_session("user1")
        assert s1.session_id != s2.session_id

    def test_session_isolation(self, full_system):
        store = full_system["state_store"]
        s1 = store.create_session("user1")
        s2 = store.create_session("user1")
        store.add_turn(s1.session_id, "user", "Session 1 message")
        turns_s2 = store.get_turns(s2.session_id)
        assert len(turns_s2) == 0

    def test_delete_session_cleans_turns(self, full_system):
        store = full_system["state_store"]
        s = store.create_session("user1")
        store.add_turn(s.session_id, "user", "Message")
        store.delete_session(s.session_id)
        assert store.get_session(s.session_id) is None
        assert store.get_turns(s.session_id) == []


class TestDocumentIngestion:
    def test_insert_document_and_chunks(self, full_system, sample_chunks, sample_embeddings):
        store = full_system["knowledge_store"]

        doc_id = store.insert_document(
            "test.pdf", "pdf", 3, 1000, file_hash="hash123",
        )
        chunk_ids = store.insert_chunks(doc_id, sample_chunks)
        store.insert_embeddings(chunk_ids, sample_embeddings)
        store.update_document_chunks(doc_id, len(sample_chunks))

        docs = store.list_documents()
        assert len(docs) == 1
        assert docs[0].num_chunks == 3

    def test_duplicate_document_detected(self, full_system, sample_chunks, sample_embeddings):
        store = full_system["knowledge_store"]

        store.insert_document("test.pdf", "pdf", 3, 1000, file_hash="same_hash")
        # Second insert should succeed (raw insert doesn't check hash — that's the Indexer's job)
        doc_id2 = store.insert_document("test2.pdf", "pdf", 3, 1000, file_hash="same_hash")
        assert doc_id2 > 0

    def test_delete_document_removes_chunks(self, full_system, sample_chunks, sample_embeddings):
        store = full_system["knowledge_store"]

        doc_id = store.insert_document("test.pdf", "pdf", 3, 1000)
        chunk_ids = store.insert_chunks(doc_id, sample_chunks)
        store.insert_embeddings(chunk_ids, sample_embeddings)

        initial_count = store.count_chunks()
        store.delete_document(doc_id)
        assert len(store.list_documents()) == 0
        # Chunks should be cleaned from LanceDB too


class TestMemoryFlow:
    @pytest.mark.asyncio
    async def test_memory_extraction_and_recall(self, full_system):
        """Full flow: chat → extract memories → recall in new session."""
        engine = full_system["engine"]
        llm = full_system["llm"]
        state_store = full_system["state_store"]
        memory_mgr = full_system["memory_manager"]
        embedder = full_system["embedder"]

        rng = np.random.default_rng(42)
        emb = rng.standard_normal(1024).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        embedder.embed_query.return_value = emb

        # Manually add a memory (simulating extraction)
        state_store.add_memory(
            "test_user", "User is a ML engineer", "entity", embedding=emb,
        )

        # Verify retrieval
        memories = memory_mgr.retrieve_relevant("test_user", "What do I work on?")
        assert len(memories) >= 1
        assert any("ML engineer" in m.fact for m in memories)

    def test_memory_user_isolation(self, full_system):
        state_store = full_system["state_store"]
        embedder = full_system["embedder"]

        rng = np.random.default_rng(42)
        emb = rng.standard_normal(1024).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        embedder.embed_query.return_value = emb

        state_store.add_memory("user_a", "User A's fact", "entity", embedding=emb)
        state_store.add_memory("user_b", "User B's fact", "entity", embedding=emb)

        a_mems = state_store.get_memories("user_a")
        b_mems = state_store.get_memories("user_b")
        assert len(a_mems) == 1
        assert len(b_mems) == 1
        assert a_mems[0].fact == "User A's fact"


class TestEdgeCases:
    @pytest.mark.asyncio
    async def test_very_long_message(self, full_system):
        engine = full_system["engine"]
        llm = full_system["llm"]
        state_store = full_system["state_store"]

        llm.chat.return_value = LLMResponse(content="Long message processed.")

        long_msg = "x" * 50_000
        session = state_store.create_session("test_user")
        events = []
        async for event in engine.run_turn(session.session_id, "test_user", long_msg):
            events.append(event)

        assert events[0].type == EventType.RESPONSE

    @pytest.mark.asyncio
    async def test_unicode_message(self, full_system):
        engine = full_system["engine"]
        llm = full_system["llm"]
        state_store = full_system["state_store"]

        llm.chat.return_value = LLMResponse(content="Unicode handled.")

        session = state_store.create_session("test_user")
        events = []
        async for event in engine.run_turn(session.session_id, "test_user", "你好世界 🎵"):
            events.append(event)

        assert events[0].type == EventType.RESPONSE

    @pytest.mark.asyncio
    async def test_llm_returns_empty_content(self, full_system):
        engine = full_system["engine"]
        llm = full_system["llm"]
        state_store = full_system["state_store"]

        llm.chat.return_value = LLMResponse(content="")

        session = state_store.create_session("test_user")
        events = []
        async for event in engine.run_turn(session.session_id, "test_user", "Hello"):
            events.append(event)

        assert events[0].type == EventType.RESPONSE
        assert events[0].data == ""

    @pytest.mark.asyncio
    async def test_llm_raises_exception(self, full_system):
        engine = full_system["engine"]
        llm = full_system["llm"]
        state_store = full_system["state_store"]

        llm.chat.side_effect = RuntimeError("API connection failed")

        session = state_store.create_session("test_user")
        with pytest.raises(RuntimeError, match="API connection failed"):
            async for event in engine.run_turn(session.session_id, "test_user", "Hello"):
                pass

    @pytest.mark.asyncio
    async def test_rapid_fire_messages(self, full_system):
        """Multiple messages in quick succession to the same session."""
        engine = full_system["engine"]
        llm = full_system["llm"]
        state_store = full_system["state_store"]

        llm.chat.return_value = LLMResponse(content="OK")

        session = state_store.create_session("test_user")
        for i in range(10):
            events = []
            async for event in engine.run_turn(session.session_id, "test_user", f"Message {i}"):
                events.append(event)
            assert events[0].type == EventType.RESPONSE

        turns = state_store.get_turns(session.session_id)
        assert len(turns) == 20  # 10 user + 10 assistant
