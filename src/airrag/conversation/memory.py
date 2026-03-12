"""Cross-session memory: extraction, retrieval, injection, conflict resolution.

Memory extraction is LLM-driven (runs in background after response is sent).
Memory retrieval uses semantic search (sqlite-vec) + keyword fallback (FTS5).
Conflict resolution: new facts override old ones with same category + high similarity.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import dataclass

import numpy as np

from airrag.config import MemoryConfig
from airrag.index.embedder import Embedder
from airrag.llm.client import LLMClient
from airrag.store.state_store import StateStore
from airrag.types import Memory, Message, Role, Turn

log = logging.getLogger(__name__)

# ── Extraction Prompt ──────────────────────────────────────────────────────

_EXTRACTION_TEMPLATE = """Given the conversation below, extract any facts worth remembering for future conversations.

Output a JSON array of memories:
[{{"fact": "...", "category": "preference|entity|decision|context"}}]

Rules:
- Only extract DURABLE facts: preferences, stated constraints, decisions, key entities.
- Do NOT extract: greetings, acknowledgments, ephemeral details, tool results.
- Be concise — each fact should be one clear sentence.
- Return [] (empty array) if nothing worth remembering.
- Output ONLY valid JSON, nothing else.

Conversation:
{conversation}

Extracted memories (JSON array):"""


@dataclass
class ExtractedMemory:
    fact: str
    category: str


# ── Memory Manager ─────────────────────────────────────────────────────────


class MemoryManager:
    """Manages cross-session memory: extraction, storage, retrieval, injection."""

    def __init__(
        self,
        config: MemoryConfig,
        state_store: StateStore,
        embedder: Embedder,
        llm: LLMClient | None = None,
    ):
        self._config = config
        self._store = state_store
        self._embedder = embedder
        self._llm = llm
        self._turns_since_extraction: dict[str, int] = {}  # session_id -> count
        self._extraction_lock = threading.Lock()

    # ── Retrieval ──────────────────────────────────────────────────────────

    def retrieve_relevant(
        self, user_id: str, query: str, top_k: int | None = None,
    ) -> list[Memory]:
        """Retrieve memories relevant to a query. Combines semantic + keyword search."""
        if not self._config.enabled:
            return []

        top_k = top_k or self._config.memories_in_context

        # Semantic search (primary)
        query_embedding = self._embedder.embed_query(query)
        semantic_results = self._store.search_memories_semantic(
            user_id, query_embedding, top_k=top_k,
            threshold=self._config.similarity_threshold,
        )

        # Keyword search (supplement)
        keyword_results = self._store.search_memories_keyword(
            user_id, query, limit=top_k,
        )

        # Merge: semantic first, then keyword (dedup by memory_id)
        seen = set()
        merged = []
        for m in semantic_results + keyword_results:
            if m.memory_id not in seen:
                seen.add(m.memory_id)
                merged.append(m)
                self._store.touch_memory(m.memory_id)

        return merged[:top_k]

    # ── Extraction ─────────────────────────────────────────────────────────

    async def maybe_extract_memories(
        self, session_id: str, user_id: str,
    ) -> list[ExtractedMemory]:
        """Extract memories from recent turns if conditions are met.

        Conditions:
        - Memory extraction is enabled
        - LLM is available
        - Enough substantive turns have accumulated since last extraction
        """
        if not self._config.enabled or not self._config.extraction_enabled:
            return []
        if not self._llm:
            return []

        # Track turns since last extraction (lock protects shared counter)
        with self._extraction_lock:
            count = self._turns_since_extraction.get(session_id, 0) + 1
            if count < self._config.extract_every_n_turns:
                self._turns_since_extraction[session_id] = count
                return []
            # Reset counter — we've reached the threshold
            self._turns_since_extraction[session_id] = 0

        # Get recent turns for extraction
        turns = self._store.get_recent_turns(session_id, max_turns=6)
        if not turns:
            return []

        # Filter trivial turns
        substantive = [
            t for t in turns
            if len(t.content.split()) >= self._config.min_turn_length
        ]
        if not substantive:
            return []

        # Extract via LLM
        extracted = await self._extract_from_turns(substantive)

        # Store each extracted memory
        stored_count = 0
        for mem in extracted:
            await self._store_memory(user_id, mem, session_id)
            stored_count += 1

        if stored_count > 0:
            log.info(f"Extracted {stored_count} memories from session {session_id}")

        return extracted

    async def _extract_from_turns(self, turns: list[Turn]) -> list[ExtractedMemory]:
        """Use LLM to extract memorable facts from conversation turns."""
        # Format conversation
        conv_text = "\n".join(
            f"{t.role.upper()}: {t.content}" for t in turns
        )

        prompt = _EXTRACTION_TEMPLATE.format(conversation=conv_text)

        try:
            response = await self._llm.chat(
                [Message(role=Role.USER, content=prompt)],
                temperature=0.0,
                max_tokens=500,
            )

            return self._parse_extraction(response.content)
        except Exception as e:
            log.warning(f"Memory extraction failed: {e}")
            return []

    def _parse_extraction(self, text: str) -> list[ExtractedMemory]:
        """Parse LLM extraction output into ExtractedMemory objects."""
        text = text.strip()

        # Try to find JSON array in the response
        start = text.find("[")
        end = text.rfind("]") + 1
        if start == -1 or end <= start:
            return []

        try:
            data = json.loads(text[start:end])
        except json.JSONDecodeError:
            log.warning(f"Failed to parse extraction JSON: {text[:200]}")
            return []

        memories = []
        valid_categories = {"preference", "entity", "decision", "context"}

        for item in data:
            if not isinstance(item, dict):
                continue
            fact = item.get("fact", "").strip()
            category = item.get("category", "context").strip().lower()

            if not fact or len(fact) < 5:
                continue
            if category not in valid_categories:
                category = "context"

            memories.append(ExtractedMemory(fact=fact, category=category))

        return memories

    async def _store_memory(
        self, user_id: str, mem: ExtractedMemory, session_id: str,
    ) -> None:
        """Store a memory with embedding and conflict resolution."""
        # Embed the fact
        embedding = await asyncio.to_thread(
            self._embedder.embed_query, mem.fact
        )

        # Check for conflicts (same category + high similarity)
        conflict = self._store.find_conflicting_memory(
            user_id, embedding, mem.category, similarity_threshold=0.9,
        )

        if conflict:
            # Deactivate old memory, replace with new
            log.info(
                f"Memory conflict: deactivating '{conflict.fact[:50]}' "
                f"→ replacing with '{mem.fact[:50]}'"
            )
            self._store.deactivate_memory(conflict.memory_id)

        # Store new memory
        self._store.add_memory(
            user_id=user_id,
            fact=mem.fact,
            category=mem.category,
            confidence=1.0,
            source_session_id=session_id,
            embedding=embedding,
        )
