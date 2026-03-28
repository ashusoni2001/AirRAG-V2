"""LLM-based entity and relationship extraction from text chunks.

Extracts (entity, relationship, entity) triples from chunk text.
Uses the LLM to identify entities and their relationships.

This runs at INDEX TIME (not query time) — can be slow.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from airrag.graph.store import Entity, Relationship

if TYPE_CHECKING:
    from airrag.llm.client import LLMClient

log = logging.getLogger(__name__)

EXTRACTION_PROMPT = """Extract entities and relationships from the following text.

Return a JSON object with:
- "entities": list of {{"name": "...", "type": "..."}}
  Types: person, organization, location, property, product, price, date, concept, document, other
- "relationships": list of {{"source": "...", "target": "...", "relation": "..."}}
  Relations: located_in, priced_at, owned_by, contains, part_of, related_to, has_feature, created_by, dated, mentions

Rules:
- Extract ONLY entities and relationships explicitly stated in the text.
- Normalize entity names (e.g., "Mr. Rochester" → "rochester", "Bandra West" → "bandra west").
- Keep it concise — max 10 entities and 10 relationships per chunk.
- If no clear entities/relationships exist, return empty lists.

Text:
---
{text}
---

Return ONLY valid JSON, no explanation:"""


async def extract_from_chunk(
    llm: "LLMClient",
    chunk_text: str,
    chunk_id: int,
) -> tuple[list[Entity], list[Relationship]]:
    """Extract entities and relationships from a single chunk.

    Args:
        llm: LLM client for extraction.
        chunk_text: The chunk text to analyze.
        chunk_id: The chunk's ID (for provenance linking).

    Returns:
        (entities, relationships) extracted from the chunk.
    """
    from airrag.types import Message, Role

    if not chunk_text or len(chunk_text.strip()) < 50:
        return [], []

    prompt = EXTRACTION_PROMPT.format(text=chunk_text[:2000])

    try:
        response = await llm.chat(
            messages=[Message(role=Role.USER, content=prompt)],
            temperature=0.0,
            max_tokens=1000,
        )

        # Parse JSON from response
        content = response.content.strip()
        # Handle markdown code blocks
        if content.startswith("```"):
            content = content.split("\n", 1)[1] if "\n" in content else content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

        data = json.loads(content)

        entities = []
        for e in data.get("entities", []):
            entities.append(Entity(
                name=e.get("name", "").lower().strip(),
                entity_type=e.get("type", "other"),
                source_chunk_ids=[chunk_id],
            ))

        relationships = []
        for r in data.get("relationships", []):
            relationships.append(Relationship(
                source=r.get("source", "").lower().strip(),
                target=r.get("target", "").lower().strip(),
                relation=r.get("relation", "related_to"),
                source_chunk_ids=[chunk_id],
            ))

        log.debug(
            f"Extracted from chunk {chunk_id}: "
            f"{len(entities)} entities, {len(relationships)} relationships"
        )
        return entities, relationships

    except json.JSONDecodeError as e:
        log.warning(f"Failed to parse extraction JSON for chunk {chunk_id}: {e}")
        return [], []
    except Exception as e:
        log.warning(f"Extraction failed for chunk {chunk_id}: {e}")
        return [], []


async def extract_from_chunks(
    llm: "LLMClient",
    chunks: list[tuple[int, str]],
    graph_store: "GraphStore",
    batch_size: int = 5,
) -> int:
    """Extract entities/relationships from multiple chunks and add to graph.

    WARNING: This makes one LLM call per chunk. For N chunks:
    - Local (Ollama): ~2-5s per chunk → N*3.5s total
    - Cloud (GPT-4o-mini): ~$0.003 per chunk → N*$0.003 total
    - Example: 1000 chunks ≈ 60 minutes (local) or $3 (cloud)

    Progress is saved incrementally every `batch_size` batches.

    Args:
        llm: LLM client.
        chunks: List of (chunk_id, chunk_text) tuples.
        graph_store: Graph store to add results to.
        batch_size: Number of concurrent extractions.

    Returns:
        Total number of entities + relationships extracted.
    """
    import asyncio

    from airrag.graph.store import GraphStore

    total_entities = 0
    total_rels = 0

    # Cost/time estimate
    n = len(chunks)
    log.warning(
        f"Graph extraction starting: {n} chunks, {n} LLM calls. "
        f"Estimated: ~{n * 3:.0f}s local, ~${n * 0.003:.2f} cloud (GPT-4o-mini)"
    )

    # Process in batches to avoid overwhelming the LLM
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]

        tasks = [
            extract_from_chunk(llm, text, chunk_id)
            for chunk_id, text in batch
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, Exception):
                log.warning(f"Batch extraction error: {result}")
                continue

            entities, relationships = result
            for entity in entities:
                graph_store.add_entity(entity)
                total_entities += 1
            for rel in relationships:
                graph_store.add_relationship(rel)
                total_rels += 1

        # Incremental save after each batch (crash-safe)
        graph_store.save()
        log.info(
            f"Graph extraction progress: {min(i + batch_size, len(chunks))}/{len(chunks)} chunks "
            f"({total_entities} entities, {total_rels} relationships so far)"
        )
    log.info(
        f"Graph extraction complete: {total_entities} entities, {total_rels} relationships"
    )
    return total_entities + total_rels
