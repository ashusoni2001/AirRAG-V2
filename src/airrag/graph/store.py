"""Knowledge graph store using networkx.

Stores entities (nodes) and relationships (edges) extracted from documents.
Each node/edge links back to the source chunk_id for provenance.

Persistence: JSON serialization to disk.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

_NO_NX = object()  # sentinel: networkx is not available, don't retry import


@dataclass
class Entity:
    """A node in the knowledge graph."""

    name: str  # normalized entity name
    entity_type: str = ""  # e.g., "property", "location", "person", "price"
    properties: dict = field(default_factory=dict)  # arbitrary metadata
    source_chunk_ids: list[int] = field(default_factory=list)


@dataclass
class Relationship:
    """An edge in the knowledge graph."""

    source: str  # source entity name
    target: str  # target entity name
    relation: str  # e.g., "located_in", "priced_at", "has_feature"
    properties: dict = field(default_factory=dict)
    source_chunk_ids: list[int] = field(default_factory=list)


class GraphStore:
    """In-memory knowledge graph with JSON persistence.

    Uses networkx for graph operations (traversal, neighbors, shortest path).
    Falls back to a simple dict-based graph if networkx is not installed.
    """

    def __init__(self, persist_path: str = "data/knowledge_graph.json"):
        self._persist_path = Path(persist_path)
        self._entities: dict[str, Entity] = {}  # name -> Entity
        self._relationships: list[Relationship] = []
        self._graph = None  # networkx.DiGraph (lazy)

    def _get_graph(self):
        """Lazy-init networkx graph."""
        if self._graph is _NO_NX:
            return None  # networkx not available, don't retry
        if self._graph is None:
            try:
                import networkx as nx
                self._graph = nx.DiGraph()
                self._rebuild_nx_graph()
            except ImportError:
                log.warning("networkx not installed — graph traversal will use simple fallback")
                self._graph = _NO_NX
                return None
        return self._graph

    def _rebuild_nx_graph(self):
        """Rebuild networkx graph from entities and relationships."""
        import networkx as nx
        self._graph = nx.DiGraph()
        for name, entity in self._entities.items():
            self._graph.add_node(name, **{
                "type": entity.entity_type,
                **entity.properties,
            })
        for rel in self._relationships:
            self._graph.add_edge(
                rel.source, rel.target,
                relation=rel.relation,
                **rel.properties,
            )

    # ── CRUD ──────────────────────────────────────────────────────────────

    def add_entity(self, entity: Entity) -> None:
        """Add or merge an entity into the graph."""
        name = entity.name.lower().strip()
        existing = self._entities.get(name)
        if existing:
            # Merge: add new chunk IDs, update properties
            existing.source_chunk_ids = list(
                set(existing.source_chunk_ids + entity.source_chunk_ids)
            )
            existing.properties.update(entity.properties)
            if entity.entity_type and not existing.entity_type:
                existing.entity_type = entity.entity_type
        else:
            entity.name = name
            self._entities[name] = entity

        # Update networkx graph if loaded
        if self._graph is not None and self._graph is not _NO_NX:
            self._graph.add_node(name, type=entity.entity_type, **entity.properties)

    def add_relationship(self, rel: Relationship) -> None:
        """Add a relationship to the graph."""
        rel.source = rel.source.lower().strip()
        rel.target = rel.target.lower().strip()
        self._relationships.append(rel)

        if self._graph is not None and self._graph is not _NO_NX:
            self._graph.add_edge(
                rel.source, rel.target,
                relation=rel.relation, **rel.properties,
            )

    def get_entity(self, name: str) -> Entity | None:
        return self._entities.get(name.lower().strip())

    def get_neighbors(self, entity_name: str, max_hops: int = 1) -> list[dict]:
        """Get entities connected to the given entity within max_hops.

        Returns list of dicts: {name, type, relation, direction, hop}.
        """
        name = entity_name.lower().strip()
        graph = self._get_graph()

        if graph is None:
            # Fallback without networkx
            return self._get_neighbors_simple(name)

        if name not in graph:
            return []

        results = []
        visited = {name}

        # BFS traversal
        frontier = [(name, 0)]
        while frontier:
            current, hop = frontier.pop(0)
            if hop >= max_hops:
                continue

            # Outgoing edges
            for _, target, data in graph.out_edges(current, data=True):
                if target not in visited:
                    visited.add(target)
                    entity = self._entities.get(target)
                    results.append({
                        "name": target,
                        "type": entity.entity_type if entity else "",
                        "relation": data.get("relation", ""),
                        "direction": "outgoing",
                        "hop": hop + 1,
                    })
                    frontier.append((target, hop + 1))

            # Incoming edges
            for source, _, data in graph.in_edges(current, data=True):
                if source not in visited:
                    visited.add(source)
                    entity = self._entities.get(source)
                    results.append({
                        "name": source,
                        "type": entity.entity_type if entity else "",
                        "relation": data.get("relation", ""),
                        "direction": "incoming",
                        "hop": hop + 1,
                    })
                    frontier.append((source, hop + 1))

        return results

    def _get_neighbors_simple(self, name: str) -> list[dict]:
        """Fallback neighbor lookup without networkx."""
        results = []
        for rel in self._relationships:
            if rel.source == name:
                entity = self._entities.get(rel.target)
                results.append({
                    "name": rel.target,
                    "type": entity.entity_type if entity else "",
                    "relation": rel.relation,
                    "direction": "outgoing",
                    "hop": 1,
                })
            elif rel.target == name:
                entity = self._entities.get(rel.source)
                results.append({
                    "name": rel.source,
                    "type": entity.entity_type if entity else "",
                    "relation": rel.relation,
                    "direction": "incoming",
                    "hop": 1,
                })
        return results

    def search_entities(self, query: str, limit: int = 10) -> list[Entity]:
        """Simple text search on entity names."""
        query_lower = query.lower()
        query_terms = query_lower.split()
        scored = []
        for name, entity in self._entities.items():
            score = sum(1 for term in query_terms if term in name)
            if query_lower in name:
                score += 2
            if score > 0:
                scored.append((entity, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [e for e, _ in scored[:limit]]

    def get_source_chunks(self, entity_name: str) -> list[int]:
        """Get chunk IDs associated with an entity."""
        entity = self.get_entity(entity_name)
        return entity.source_chunk_ids if entity else []

    @property
    def node_count(self) -> int:
        return len(self._entities)

    @property
    def edge_count(self) -> int:
        return len(self._relationships)

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self) -> None:
        """Persist graph to JSON file (crash-safe via temp + rename)."""
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "entities": {k: asdict(v) for k, v in self._entities.items()},
            "relationships": [asdict(r) for r in self._relationships],
        }
        tmp_path = self._persist_path.with_suffix(".tmp")
        with open(tmp_path, "w") as f:
            json.dump(data, f, indent=2)
        tmp_path.replace(self._persist_path)  # atomic on POSIX, near-atomic on Windows
        log.info(
            f"Graph saved: {self.node_count} nodes, {self.edge_count} edges "
            f"→ {self._persist_path}"
        )

    def load(self) -> bool:
        """Load graph from JSON file. Returns True if loaded."""
        if not self._persist_path.exists():
            return False

        with open(self._persist_path) as f:
            data = json.load(f)

        self._entities = {}
        for name, edata in data.get("entities", {}).items():
            self._entities[name] = Entity(**edata)

        self._relationships = []
        for rdata in data.get("relationships", []):
            self._relationships.append(Relationship(**rdata))

        # Rebuild networkx graph
        if self._graph is not None and self._graph is not _NO_NX:
            self._rebuild_nx_graph()

        log.info(
            f"Graph loaded: {self.node_count} nodes, {self.edge_count} edges "
            f"← {self._persist_path}"
        )
        return True

    def clear(self) -> None:
        """Clear all graph data."""
        self._entities.clear()
        self._relationships.clear()
        if self._graph is not None and self._graph is not _NO_NX:
            self._graph.clear()
