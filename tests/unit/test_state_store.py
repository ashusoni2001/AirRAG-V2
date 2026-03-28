"""Tests for StateStore: sessions, turns, and memories."""

import numpy as np
import pytest

from airrag.store.state_store import StateStore


@pytest.fixture
def store(tmp_path):
    """Connected StateStore with temporary database."""
    db_path = str(tmp_path / "state.db")
    s = StateStore(db_path)
    s.connect(embedding_dim=1024)
    yield s
    s.close()


class TestStateStoreConnection:
    def test_connect_creates_db(self, tmp_path):
        db_path = str(tmp_path / "subdir" / "test.db")
        s = StateStore(db_path)
        s.connect()
        assert s.conn is not None
        s.close()

    def test_conn_raises_before_connect(self):
        s = StateStore("dummy.db")
        with pytest.raises(RuntimeError, match="not connected"):
            _ = s.conn

    def test_close_and_reconnect(self, store):
        store.close()
        with pytest.raises(RuntimeError):
            _ = store.conn

    def test_context_manager(self, tmp_path):
        db_path = str(tmp_path / "ctx.db")
        with StateStore(db_path) as s:
            assert s.conn is not None
        # Should be closed after exiting


class TestSessions:
    def test_create_session(self, store):
        session = store.create_session("user1")
        assert session.session_id.startswith("sess_")
        assert session.user_id == "user1"
        assert session.title == ""

    def test_create_session_with_title(self, store):
        session = store.create_session("user1", title="Test Session")
        assert session.title == "Test Session"

    def test_get_session(self, store):
        session = store.create_session("user1")
        loaded = store.get_session(session.session_id)
        assert loaded is not None
        assert loaded.session_id == session.session_id

    def test_get_nonexistent_session(self, store):
        result = store.get_session("nonexistent_id")
        assert result is None

    def test_list_sessions(self, store):
        store.create_session("user1", title="First")
        store.create_session("user1", title="Second")
        store.create_session("user2", title="Other User")
        sessions = store.list_sessions("user1")
        assert len(sessions) == 2
        titles = {s.title for s in sessions}
        assert titles == {"First", "Second"}

    def test_list_sessions_empty(self, store):
        sessions = store.list_sessions("nobody")
        assert sessions == []

    def test_update_session_title(self, store):
        session = store.create_session("user1")
        store.update_session_title(session.session_id, "New Title")
        loaded = store.get_session(session.session_id)
        assert loaded.title == "New Title"

    def test_delete_session(self, store):
        session = store.create_session("user1")
        store.delete_session(session.session_id)
        loaded = store.get_session(session.session_id)
        assert loaded is None

    def test_delete_session_cascades_turns(self, store):
        session = store.create_session("user1")
        store.add_turn(session.session_id, "user", "Hello")
        store.delete_session(session.session_id)
        turns = store.get_turns(session.session_id)
        assert len(turns) == 0


class TestTurns:
    def test_add_and_get_turn(self, store):
        session = store.create_session("user1")
        turn_id = store.add_turn(session.session_id, "user", "Hello")
        assert turn_id > 0
        turns = store.get_turns(session.session_id)
        assert len(turns) == 1
        assert turns[0].content == "Hello"
        assert turns[0].role == "user"

    def test_multiple_turns_order(self, store):
        session = store.create_session("user1")
        store.add_turn(session.session_id, "user", "First")
        store.add_turn(session.session_id, "assistant", "Second")
        store.add_turn(session.session_id, "user", "Third")
        turns = store.get_turns(session.session_id)
        assert len(turns) == 3
        assert [t.content for t in turns] == ["First", "Second", "Third"]

    def test_get_recent_turns(self, store):
        session = store.create_session("user1")
        for i in range(10):
            store.add_turn(session.session_id, "user", f"Message {i}")
        recent = store.get_recent_turns(session.session_id, max_turns=3)
        assert len(recent) == 3
        assert recent[0].content == "Message 7"
        assert recent[2].content == "Message 9"

    def test_get_recent_turns_fewer_than_max(self, store):
        session = store.create_session("user1")
        store.add_turn(session.session_id, "user", "Only one")
        recent = store.get_recent_turns(session.session_id, max_turns=10)
        assert len(recent) == 1

    def test_count_turns(self, store):
        session = store.create_session("user1")
        assert store.count_turns(session.session_id) == 0
        store.add_turn(session.session_id, "user", "Hello")
        assert store.count_turns(session.session_id) == 1

    def test_turn_with_empty_content(self, store):
        session = store.create_session("user1")
        store.add_turn(session.session_id, "assistant", "")
        turns = store.get_turns(session.session_id)
        assert turns[0].content == ""

    def test_turn_with_very_long_content(self, store):
        session = store.create_session("user1")
        long_content = "x" * 100_000
        store.add_turn(session.session_id, "user", long_content)
        turns = store.get_turns(session.session_id)
        assert len(turns[0].content) == 100_000

    def test_turn_with_unicode(self, store):
        session = store.create_session("user1")
        store.add_turn(session.session_id, "user", "你好世界 🎵 héllo")
        turns = store.get_turns(session.session_id)
        assert turns[0].content == "你好世界 🎵 héllo"

    def test_turn_touches_session(self, store):
        session = store.create_session("user1")
        original_updated = session.updated_at
        store.add_turn(session.session_id, "user", "Hello")
        loaded = store.get_session(session.session_id)
        # updated_at should change (or at least not be empty)
        assert loaded.updated_at >= original_updated


class TestMemories:
    def test_add_memory_without_embedding(self, store):
        mem_id = store.add_memory("user1", "Likes Python", "preference")
        assert mem_id > 0
        memories = store.get_memories("user1")
        assert len(memories) == 1
        assert memories[0].fact == "Likes Python"

    def test_add_memory_with_embedding(self, store, sample_embedding):
        mem_id = store.add_memory("user1", "Uses CUDA", "entity", embedding=sample_embedding)
        assert mem_id > 0

    def test_count_memories(self, store):
        assert store.count_memories("user1") == 0
        store.add_memory("user1", "Fact 1", "entity")
        store.add_memory("user1", "Fact 2", "preference")
        assert store.count_memories("user1") == 2

    def test_count_memories_active_only(self, store):
        mem_id = store.add_memory("user1", "Old fact", "entity")
        store.add_memory("user1", "Active fact", "entity")
        store.deactivate_memory(mem_id)
        assert store.count_memories("user1", active_only=True) == 1
        assert store.count_memories("user1", active_only=False) == 2

    def test_deactivate_memory(self, store):
        mem_id = store.add_memory("user1", "Temporary", "context")
        store.deactivate_memory(mem_id)
        active = store.get_memories("user1", active_only=True)
        assert len(active) == 0

    def test_touch_memory(self, store):
        mem_id = store.add_memory("user1", "Often accessed", "preference")
        store.touch_memory(mem_id)
        store.touch_memory(mem_id)
        memories = store.get_memories("user1")
        assert memories[0].access_count == 2

    def test_semantic_search_empty(self, store, sample_embedding):
        results = store.search_memories_semantic("user1", sample_embedding)
        assert results == []

    def test_semantic_search_finds_similar(self, store):
        rng = np.random.default_rng(42)
        base = rng.standard_normal(1024).astype(np.float32)
        base = base / np.linalg.norm(base)

        # Add a memory with this embedding
        store.add_memory("user1", "Base fact", "entity", embedding=base)

        # Search with a similar vector (small perturbation)
        query = base + rng.standard_normal(1024).astype(np.float32) * 0.01
        query = query / np.linalg.norm(query)

        results = store.search_memories_semantic("user1", query, threshold=0.5)
        assert len(results) >= 1
        assert results[0].fact == "Base fact"

    def test_keyword_search(self, store):
        store.add_memory("user1", "User likes machine learning and Python", "preference")
        store.add_memory("user1", "User owns a KORG keyboard", "entity")
        results = store.search_memories_keyword("user1", "machine learning")
        assert len(results) >= 1
        assert any("machine" in m.fact.lower() for m in results)

    def test_keyword_search_empty_query(self, store):
        store.add_memory("user1", "Some fact", "entity")
        results = store.search_memories_keyword("user1", "")
        assert results == []

    def test_keyword_search_special_chars(self, store):
        store.add_memory("user1", "Budget is $2000", "decision")
        # Special chars should be sanitized
        results = store.search_memories_keyword("user1", "$2000 budget!!!")
        # Should not crash
        assert isinstance(results, list)

    def test_find_conflicting_memory(self, store):
        rng = np.random.default_rng(42)
        emb = rng.standard_normal(1024).astype(np.float32)
        emb = emb / np.linalg.norm(emb)

        store.add_memory("user1", "Budget is 1000", "decision", embedding=emb)
        # Same category, very similar embedding
        conflict = store.find_conflicting_memory("user1", emb, "decision", similarity_threshold=0.5)
        assert conflict is not None
        assert conflict.fact == "Budget is 1000"

    def test_find_conflicting_memory_different_category(self, store):
        rng = np.random.default_rng(42)
        emb = rng.standard_normal(1024).astype(np.float32)
        emb = emb / np.linalg.norm(emb)

        store.add_memory("user1", "Budget is 1000", "decision", embedding=emb)
        # Different category — should not conflict
        conflict = store.find_conflicting_memory("user1", emb, "preference", similarity_threshold=0.5)
        assert conflict is None

    def test_memories_isolated_by_user(self, store):
        store.add_memory("user1", "Fact for user1", "entity")
        store.add_memory("user2", "Fact for user2", "entity")
        u1 = store.get_memories("user1")
        u2 = store.get_memories("user2")
        assert len(u1) == 1
        assert len(u2) == 1
        assert u1[0].fact == "Fact for user1"
        assert u2[0].fact == "Fact for user2"


class TestUsers:
    def test_create_user(self, store):
        user = store.create_user("u1", role="admin", display_name="Alice")
        assert user.user_id == "u1"
        assert user.role.value == "admin"
        assert user.display_name == "Alice"
        assert user.is_active is True

    def test_get_user(self, store):
        store.create_user("u1", role="employee", display_name="Bob")
        user = store.get_user("u1")
        assert user is not None
        assert user.user_id == "u1"
        assert user.role.value == "employee"

    def test_get_user_not_found(self, store):
        assert store.get_user("nonexistent") is None

    def test_get_user_by_channel(self, store):
        store.create_user(
            "wa_123", role="employee", channel="whatsapp", channel_user_id="919876543210",
        )
        user = store.get_user_by_channel("whatsapp", "919876543210")
        assert user is not None
        assert user.user_id == "wa_123"

    def test_get_user_by_channel_not_found(self, store):
        assert store.get_user_by_channel("telegram", "unknown") is None

    def test_update_user_role(self, store):
        store.create_user("u1", role="employee")
        updated = store.update_user_role("u1", "admin")
        assert updated is True
        user = store.get_user("u1")
        assert user.role.value == "admin"

    def test_update_user_role_not_found(self, store):
        assert store.update_user_role("nonexistent", "admin") is False

    def test_get_or_create_user_creates(self, store):
        user = store.get_or_create_user("whatsapp", "919876543210", display_name="Test")
        assert user.user_id == "whatsapp_919876543210"
        assert user.role.value == "employee"
        assert user.channel == "whatsapp"

    def test_get_or_create_user_returns_existing(self, store):
        store.create_user(
            "wa_919876543210", role="admin", channel="whatsapp", channel_user_id="919876543210",
        )
        user = store.get_or_create_user("whatsapp", "919876543210")
        assert user.role.value == "admin"  # existing, not overwritten to employee


class TestDocumentPermissions:
    def test_has_permission_false_by_default(self, store):
        store.create_user("u1")
        assert store.has_document_permission("u1", doc_id=1) is False

    def test_grant_permission(self, store):
        store.create_user("u1")
        store.grant_document_permission("u1", doc_id=5, granted_by="admin1")
        assert store.has_document_permission("u1", doc_id=5) is True

    def test_grant_is_per_document(self, store):
        store.create_user("u1")
        store.grant_document_permission("u1", doc_id=5, granted_by="admin1")
        assert store.has_document_permission("u1", doc_id=5) is True
        assert store.has_document_permission("u1", doc_id=6) is False

    def test_revoke_permission(self, store):
        store.create_user("u1")
        store.grant_document_permission("u1", doc_id=5, granted_by="admin1")
        store.revoke_document_permission("u1", doc_id=5)
        assert store.has_document_permission("u1", doc_id=5) is False

    def test_grant_idempotent(self, store):
        store.create_user("u1")
        store.grant_document_permission("u1", doc_id=5, granted_by="admin1")
        store.grant_document_permission("u1", doc_id=5, granted_by="admin2")
        assert store.has_document_permission("u1", doc_id=5) is True

    def test_list_user_permissions(self, store):
        store.create_user("u1")
        store.grant_document_permission("u1", doc_id=3, granted_by="admin")
        store.grant_document_permission("u1", doc_id=7, granted_by="admin")
        store.grant_document_permission("u1", doc_id=10, granted_by="admin")
        perms = store.list_user_permissions("u1")
        assert sorted(perms) == [3, 7, 10]

    def test_permissions_isolated_by_user(self, store):
        store.create_user("u1")
        store.create_user("u2")
        store.grant_document_permission("u1", doc_id=5, granted_by="admin")
        assert store.has_document_permission("u1", doc_id=5) is True
        assert store.has_document_permission("u2", doc_id=5) is False
