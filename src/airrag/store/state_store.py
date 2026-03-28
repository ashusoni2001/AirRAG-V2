"""State store: sessions, turns, and memories in SQLite.

Phase 1: Sessions + turns CRUD.
Phase 3: Memory semantic search via sqlite-vec, FTS5 on facts.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import struct
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

import numpy as np

from airrag.types import Memory, Session, Turn


def _serialize_f32(v: np.ndarray) -> bytes:
    """Serialize a float32 numpy vector to bytes for sqlite-vec."""
    return struct.pack(f"{len(v)}f", *v.tolist())


def _deserialize_f32(b: bytes) -> np.ndarray:
    """Deserialize bytes back to float32 numpy vector."""
    dim = len(b) // 4
    return np.array(struct.unpack(f"{dim}f", b), dtype=np.float32)


class StateStore:
    """SQLite store for conversation state: sessions, turns, and memories."""

    def __init__(self, db_path: str = "data/state.db"):
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None
        self._write_lock = threading.Lock()

    def connect(self, embedding_dim: int = 1024) -> None:
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

        # Load sqlite-vec for memory semantic search
        self._conn.enable_load_extension(True)
        import sqlite_vec
        sqlite_vec.load(self._conn)
        self._conn.enable_load_extension(False)

        self._embedding_dim = embedding_dim
        self._create_tables()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def conn(self) -> sqlite3.Connection:
        if not self._conn:
            raise RuntimeError("StateStore not connected. Call connect() first.")
        return self._conn

    # ── Schema ─────────────────────────────────────────────────────────────

    def _create_tables(self) -> None:
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_user
                ON sessions(user_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_updated
                ON sessions(updated_at DESC);

            CREATE TABLE IF NOT EXISTS turns (
                turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tool_calls_json TEXT,
                tool_results_json TEXT,
                token_count INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_turns_session
                ON turns(session_id, turn_id);

            CREATE TABLE IF NOT EXISTS memories (
                memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                fact TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence REAL DEFAULT 1.0,
                source_session_id TEXT,
                source_turn_id INTEGER,
                embedding BLOB,
                created_at TEXT NOT NULL,
                last_accessed TEXT,
                access_count INTEGER DEFAULT 0,
                is_active INTEGER DEFAULT 1
            );

            CREATE INDEX IF NOT EXISTS idx_memories_user
                ON memories(user_id, is_active);
            CREATE INDEX IF NOT EXISTS idx_memories_category
                ON memories(user_id, category);

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                USING fts5(fact, content='memories', content_rowid='memory_id');

            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                display_name TEXT DEFAULT '',
                role TEXT NOT NULL DEFAULT 'employee',
                channel TEXT DEFAULT '',
                channel_user_id TEXT DEFAULT '',
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_users_channel
                ON users(channel, channel_user_id);

            CREATE TABLE IF NOT EXISTS document_permissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                doc_id INTEGER NOT NULL,
                can_download INTEGER NOT NULL DEFAULT 0,
                granted_by TEXT DEFAULT '',
                granted_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_doc_perms_user
                ON document_permissions(user_id);
            CREATE INDEX IF NOT EXISTS idx_doc_perms_doc
                ON document_permissions(doc_id);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_doc_perms_user_doc
                ON document_permissions(user_id, doc_id);
        """)

        # sqlite-vec table for memory embeddings
        existing = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='vec_memories'"
        ).fetchone()
        if not existing:
            self.conn.execute(
                f"CREATE VIRTUAL TABLE vec_memories USING vec0(embedding float[{self._embedding_dim}])"
            )

        self.conn.commit()

    # ── Sessions ───────────────────────────────────────────────────────────

    def create_session(self, user_id: str, title: str = "", session_id: str = "") -> Session:
        if not session_id:
            session_id = f"sess_{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        with self._write_lock:
            self.conn.execute(
                "INSERT OR IGNORE INTO sessions (session_id, user_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, user_id, title, now, now),
            )
            self.conn.commit()
        # Return the session (whether newly created or already existing)
        return self.get_session(session_id)

    def get_session(self, session_id: str) -> Session | None:
        row = self.conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not row:
            return None
        return Session(**dict(row))

    def list_sessions(self, user_id: str, limit: int = 50) -> list[Session]:
        rows = self.conn.execute(
            "SELECT * FROM sessions WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [Session(**dict(r)) for r in rows]

    def update_session_title(self, session_id: str, title: str) -> None:
        with self._write_lock:
            self.conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                (title, _now_iso(), session_id),
            )
            self.conn.commit()

    def touch_session(self, session_id: str) -> None:
        with self._write_lock:
            self.conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (_now_iso(), session_id),
            )
            self.conn.commit()

    def delete_session(self, session_id: str) -> None:
        with self._write_lock:
            self.conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
            self.conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            self.conn.commit()

    def cleanup_old_sessions(self, max_age_days: int = 30) -> int:
        """Delete sessions older than max_age_days. Returns count of deleted sessions."""
        from datetime import datetime, timedelta, timezone
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max_age_days)).isoformat()

        with self._write_lock:
            # Find old sessions
            rows = self.conn.execute(
                "SELECT session_id FROM sessions WHERE updated_at < ?", (cutoff,)
            ).fetchall()

            if not rows:
                return 0

            session_ids = [r[0] for r in rows]
            placeholders = ",".join("?" * len(session_ids))

            # Delete turns first (FK-like cleanup), then sessions
            self.conn.execute(
                f"DELETE FROM turns WHERE session_id IN ({placeholders})", session_ids
            )
            self.conn.execute(
                f"DELETE FROM sessions WHERE session_id IN ({placeholders})", session_ids
            )
            self.conn.commit()
            return len(session_ids)

    # ── Turns ──────────────────────────────────────────────────────────────

    def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: list[dict] | None = None,
        tool_results: list[dict] | None = None,
        token_count: int = 0,
    ) -> int:
        now = _now_iso()
        with self._write_lock:
            cursor = self.conn.execute(
                "INSERT INTO turns (session_id, role, content, tool_calls_json, "
                "tool_results_json, token_count, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    role,
                    content,
                    json.dumps(tool_calls) if tool_calls else None,
                    json.dumps(tool_results) if tool_results else None,
                    token_count,
                    now,
                ),
            )
            self.conn.commit()
        self.touch_session(session_id)
        return cursor.lastrowid

    def get_turns(
        self, session_id: str, limit: int | None = None, offset: int = 0
    ) -> list[Turn]:
        sql = "SELECT * FROM turns WHERE session_id = ? ORDER BY turn_id ASC"
        params: list = [session_id]
        if limit:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        rows = self.conn.execute(sql, params).fetchall()
        return [Turn(**dict(r)) for r in rows]

    def get_recent_turns(self, session_id: str, max_turns: int = 50) -> list[Turn]:
        """Get the most recent N turns, in chronological order."""
        rows = self.conn.execute(
            "SELECT * FROM ("
            "  SELECT * FROM turns WHERE session_id = ? ORDER BY turn_id DESC LIMIT ?"
            ") ORDER BY turn_id ASC",
            (session_id, max_turns),
        ).fetchall()
        return [Turn(**dict(r)) for r in rows]

    def count_turns(self, session_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM turns WHERE session_id = ?", (session_id,)
        ).fetchone()
        return row[0]

    def get_user_turns(
        self,
        user_id: str,
        limit: int = 20,
        role_filter: str | None = None,
        keyword: str | None = None,
    ) -> list[tuple[Turn, str]]:
        """Get recent turns across ALL sessions for a user, newest first.

        Returns list of (Turn, session_title) tuples.
        """
        sql = (
            "SELECT t.*, s.title AS session_title "
            "FROM turns t "
            "JOIN sessions s ON t.session_id = s.session_id "
            "WHERE s.user_id = ?"
        )
        params: list = [user_id]

        if role_filter:
            sql += " AND t.role = ?"
            params.append(role_filter)

        if keyword:
            sql += " AND t.content LIKE ?"
            params.append(f"%{keyword}%")

        sql += " ORDER BY t.created_at DESC LIMIT ?"
        params.append(limit)

        rows = self.conn.execute(sql, params).fetchall()

        results = []
        for r in rows:
            d = dict(r)
            session_title = d.pop("session_title", "")
            results.append((Turn(**d), session_title))

        return results

    # ── Memories ────────────────────────────────────────────────────────────

    def add_memory(
        self,
        user_id: str,
        fact: str,
        category: str,
        confidence: float = 1.0,
        source_session_id: str = "",
        source_turn_id: int = 0,
        embedding: np.ndarray | None = None,
    ) -> int:
        emb_bytes = _serialize_f32(embedding) if embedding is not None else None
        with self._write_lock:
            cursor = self.conn.execute(
                "INSERT INTO memories (user_id, fact, category, confidence, "
                "source_session_id, source_turn_id, embedding, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (user_id, fact, category, confidence, source_session_id,
                 source_turn_id, emb_bytes, _now_iso()),
            )
            memory_id = cursor.lastrowid

            # Sync to FTS5
            self.conn.execute(
                "INSERT INTO memories_fts (rowid, fact) VALUES (?, ?)",
                (memory_id, fact),
            )

            # Sync to vec index
            if emb_bytes is not None:
                self.conn.execute(
                    "INSERT INTO vec_memories (rowid, embedding) VALUES (?, ?)",
                    (memory_id, emb_bytes),
                )

            self.conn.commit()
        return memory_id

    def get_memories(
        self, user_id: str, active_only: bool = True, limit: int = 100
    ) -> list[Memory]:
        sql = "SELECT * FROM memories WHERE user_id = ?"
        params: list = [user_id]
        if active_only:
            sql += " AND is_active = 1"
        sql += " ORDER BY access_count DESC, created_at DESC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_memory(r) for r in rows]

    def search_memories_semantic(
        self, user_id: str, query_embedding: np.ndarray, top_k: int = 5,
        threshold: float = 0.5,
    ) -> list[Memory]:
        """Semantic search over memories using cosine similarity via sqlite-vec."""
        # Get candidate memory IDs from vec search
        vec_rows = self.conn.execute(
            "SELECT rowid, distance FROM vec_memories "
            "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
            (_serialize_f32(query_embedding), top_k * 3),  # over-fetch to filter by user
        ).fetchall()

        if not vec_rows:
            return []

        # Filter by user_id and active status
        candidate_ids = [r[0] for r in vec_rows]
        ph = ",".join("?" for _ in candidate_ids)
        rows = self.conn.execute(
            f"SELECT * FROM memories WHERE memory_id IN ({ph}) "
            f"AND user_id = ? AND is_active = 1",
            candidate_ids + [user_id],
        ).fetchall()

        # Map to Memory objects with distance-based scoring
        dist_map = {r[0]: r[1] for r in vec_rows}
        memories = []
        for r in rows:
            mem = _row_to_memory(r)
            # sqlite-vec returns L2 distance; lower = more similar
            # For normalized vectors: L2² = 2*(1 - cos_sim), so cos_sim = 1 - L2²/2
            dist = dist_map.get(mem.memory_id, 2.0)
            similarity = max(0.0, 1.0 - (dist ** 2) / 2.0)
            if similarity >= threshold:
                mem.confidence = similarity  # reuse confidence for ranking
                memories.append(mem)

        # Sort by similarity (stored in confidence) descending
        memories.sort(key=lambda m: m.confidence, reverse=True)
        return memories[:top_k]

    def search_memories_keyword(
        self, user_id: str, query: str, limit: int = 10,
    ) -> list[Memory]:
        """FTS5 keyword search over memory facts."""
        import re
        safe_q = re.sub(r"[^\w\s]", " ", query)
        words = [w for w in safe_q.lower().split() if len(w) > 2]
        if not words:
            return []

        fts_query = " OR ".join(words)
        try:
            fts_rows = self.conn.execute(
                "SELECT rowid FROM memories_fts WHERE memories_fts MATCH ? LIMIT ?",
                (fts_query, limit * 2),
            ).fetchall()
        except sqlite3.OperationalError:
            return []

        if not fts_rows:
            return []

        candidate_ids = [r[0] for r in fts_rows]
        ph = ",".join("?" for _ in candidate_ids)
        rows = self.conn.execute(
            f"SELECT * FROM memories WHERE memory_id IN ({ph}) "
            f"AND user_id = ? AND is_active = 1 LIMIT ?",
            candidate_ids + [user_id, limit],
        ).fetchall()

        return [_row_to_memory(r) for r in rows]

    def find_conflicting_memory(
        self, user_id: str, new_embedding: np.ndarray, category: str,
        similarity_threshold: float = 0.9,
    ) -> Memory | None:
        """Find an existing memory that conflicts with a new one.

        Conflict = same category + high semantic similarity (>0.9).
        """
        candidates = self.search_memories_semantic(
            user_id, new_embedding, top_k=3, threshold=similarity_threshold,
        )
        for mem in candidates:
            if mem.category == category:
                return mem
        return None

    def deactivate_memory(self, memory_id: int) -> None:
        with self._write_lock:
            self.conn.execute(
                "UPDATE memories SET is_active = 0 WHERE memory_id = ?", (memory_id,)
            )
            self.conn.commit()

    def touch_memory(self, memory_id: int) -> None:
        with self._write_lock:
            self.conn.execute(
                "UPDATE memories SET access_count = access_count + 1, last_accessed = ? "
                "WHERE memory_id = ?",
                (_now_iso(), memory_id),
            )
            self.conn.commit()

    def count_memories(self, user_id: str, active_only: bool = True) -> int:
        sql = "SELECT COUNT(*) FROM memories WHERE user_id = ?"
        params: list = [user_id]
        if active_only:
            sql += " AND is_active = 1"
        return self.conn.execute(sql, params).fetchone()[0]


    # ── Users ──────────────────────────────────────────────────────────────

    def get_user(self, user_id: str) -> "User | None":
        """Get a user by internal user_id."""
        from airrag.auth.models import Role, User

        row = self.conn.execute(
            "SELECT * FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        if not row:
            return None
        return User(
            user_id=row["user_id"],
            role=Role(row["role"]),
            display_name=row["display_name"],
            channel=row["channel"],
            channel_user_id=row["channel_user_id"],
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_user_by_channel(self, channel: str, channel_user_id: str) -> "User | None":
        """Look up a user by their channel-specific ID (phone number, chat_id)."""
        from airrag.auth.models import Role, User

        row = self.conn.execute(
            "SELECT * FROM users WHERE channel = ? AND channel_user_id = ?",
            (channel, channel_user_id),
        ).fetchone()
        if not row:
            return None
        return User(
            user_id=row["user_id"],
            role=Role(row["role"]),
            display_name=row["display_name"],
            channel=row["channel"],
            channel_user_id=row["channel_user_id"],
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_user(
        self,
        user_id: str,
        role: str = "employee",
        display_name: str = "",
        channel: str = "",
        channel_user_id: str = "",
    ) -> "User":
        """Create a new user. Returns the created User."""
        from airrag.auth.models import Role, User

        now = _now_iso()
        with self._write_lock:
            self.conn.execute(
                "INSERT INTO users (user_id, role, display_name, channel, channel_user_id, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (user_id, role, display_name, channel, channel_user_id, now, now),
            )
            self.conn.commit()
        log.info(f"Created user: {user_id} role={role} channel={channel}")
        return User(
            user_id=user_id,
            role=Role(role),
            display_name=display_name,
            channel=channel,
            channel_user_id=channel_user_id,
            is_active=True,
            created_at=now,
            updated_at=now,
        )

    def update_user_role(self, user_id: str, new_role: str) -> bool:
        """Update a user's role. Returns True if user was found and updated."""
        now = _now_iso()
        with self._write_lock:
            cursor = self.conn.execute(
                "UPDATE users SET role = ?, updated_at = ? WHERE user_id = ?",
                (new_role, now, user_id),
            )
            self.conn.commit()
        updated = cursor.rowcount > 0
        if updated:
            log.info(f"Updated user {user_id} role to {new_role}")
        return updated

    def get_or_create_user(
        self,
        channel: str,
        channel_user_id: str,
        display_name: str = "",
    ) -> "User":
        """Look up user by channel ID. Auto-create as employee if not found.

        Safe under concurrent access: if two requests race to create the same
        user, the second INSERT hits a PRIMARY KEY conflict and we fall back
        to a GET.
        """
        user = self.get_user_by_channel(channel, channel_user_id)
        if user:
            return user
        # Auto-register with a deterministic user_id based on channel
        user_id = f"{channel}_{channel_user_id}"
        try:
            return self.create_user(
                user_id=user_id,
                role="employee",
                display_name=display_name,
                channel=channel,
                channel_user_id=channel_user_id,
            )
        except sqlite3.IntegrityError:
            # Concurrent create — the other request won the race
            user = self.get_user_by_channel(channel, channel_user_id)
            if user:
                return user
            # PK conflict with different channel — look up by user_id directly
            user = self.get_user(user_id)
            if user:
                return user
            raise  # Unexpected — re-raise

    # ── Document Permissions ──────────────────────────────────────────────

    def has_document_permission(self, user_id: str, doc_id: int) -> bool:
        """Check if user has explicit download permission for a document."""
        row = self.conn.execute(
            "SELECT can_download FROM document_permissions "
            "WHERE user_id = ? AND doc_id = ?",
            (user_id, doc_id),
        ).fetchone()
        return bool(row and row["can_download"])

    def grant_document_permission(
        self, user_id: str, doc_id: int, granted_by: str,
    ) -> None:
        """Grant download permission for a document to a user."""
        now = _now_iso()
        with self._write_lock:
            self.conn.execute(
                "INSERT INTO document_permissions (user_id, doc_id, can_download, granted_by, granted_at) "
                "VALUES (?, ?, 1, ?, ?) "
                "ON CONFLICT(user_id, doc_id) DO UPDATE SET "
                "can_download = 1, granted_by = excluded.granted_by, granted_at = excluded.granted_at",
                (user_id, doc_id, granted_by, now),
            )
            self.conn.commit()
        log.info(f"Granted download permission: user={user_id} doc={doc_id} by={granted_by}")

    def revoke_document_permission(self, user_id: str, doc_id: int) -> None:
        """Revoke download permission for a document from a user."""
        with self._write_lock:
            self.conn.execute(
                "UPDATE document_permissions SET can_download = 0 "
                "WHERE user_id = ? AND doc_id = ?",
                (user_id, doc_id),
            )
            self.conn.commit()
        log.info(f"Revoked download permission: user={user_id} doc={doc_id}")

    def list_user_permissions(self, user_id: str) -> list[int]:
        """Get list of doc_ids the user has download permission for."""
        rows = self.conn.execute(
            "SELECT doc_id FROM document_permissions "
            "WHERE user_id = ? AND can_download = 1",
            (user_id,),
        ).fetchall()
        return [r["doc_id"] for r in rows]


def _row_to_memory(r) -> Memory:
    return Memory(
        memory_id=r["memory_id"],
        user_id=r["user_id"],
        fact=r["fact"],
        category=r["category"],
        confidence=r["confidence"],
        source_session_id=r["source_session_id"] or "",
        is_active=bool(r["is_active"]),
        created_at=r["created_at"],
        access_count=r["access_count"],
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
