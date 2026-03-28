"""Graph search tool: find entities and their relationships.

The agent uses this tool when the user asks relational questions:
- "How does X relate to Y?"
- "What properties are near Bandra?"
- "Who owns this building?"

Complements rag_search — graph finds connections, RAG finds content.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from airrag.conversation.engine import ToolDef

if TYPE_CHECKING:
    from airrag.graph.store import GraphStore

log = logging.getLogger(__name__)


def create_graph_search_tool(graph_store: "GraphStore") -> ToolDef:
    """Create the graph_search tool for the agent."""

    async def handler(query: str, entity: str = "", max_hops: int = 2, **kwargs) -> str:
        """Search the knowledge graph for entities and relationships."""
        results_parts = []

        # If a specific entity is given, look it up directly
        if entity:
            ent = graph_store.get_entity(entity)
            if ent:
                results_parts.append(
                    f"**Entity: {ent.name}** (type: {ent.entity_type})\n"
                    f"  Properties: {ent.properties or 'none'}"
                )
                neighbors = graph_store.get_neighbors(ent.name, max_hops=max_hops)
                if neighbors:
                    results_parts.append("\n**Connected entities:**")
                    for n in neighbors[:20]:
                        arrow = "→" if n["direction"] == "outgoing" else "←"
                        results_parts.append(
                            f"  {arrow} {n['name']} ({n['type']}) "
                            f"[{n['relation']}] (hop {n['hop']})"
                        )
            else:
                results_parts.append(f"Entity '{entity}' not found in the knowledge graph.")

        # Also search by query terms
        if query:
            matches = graph_store.search_entities(query, limit=10)
            if matches:
                results_parts.append(f"\n**Entities matching '{query}':**")
                for ent in matches:
                    neighbors = graph_store.get_neighbors(ent.name, max_hops=1)
                    conn_str = ""
                    if neighbors:
                        conn_names = [n["name"] for n in neighbors[:5]]
                        conn_str = f" → connected to: {', '.join(conn_names)}"
                    results_parts.append(
                        f"  - **{ent.name}** ({ent.entity_type}){conn_str}"
                    )
            elif not entity:
                results_parts.append(
                    f"No entities found matching '{query}' in the knowledge graph."
                )

        if not results_parts:
            return "No results found in the knowledge graph. Try using rag_search instead."

        # Add graph stats
        results_parts.append(
            f"\n_Graph: {graph_store.node_count} entities, "
            f"{graph_store.edge_count} relationships_"
        )

        return "\n".join(results_parts)

    return ToolDef(
        name="graph_search",
        description=(
            "Search the knowledge graph for entities and their relationships. "
            "Use this when the user asks about connections, relationships, or "
            "wants to explore how things are related in the indexed documents. "
            "For factual content, use rag_search instead."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Search query — entity name or topic to find in the graph."
                    ),
                },
                "entity": {
                    "type": "string",
                    "description": (
                        "Optional: specific entity name to look up and find connections for."
                    ),
                },
                "max_hops": {
                    "type": "integer",
                    "description": "How many relationship hops to traverse (default: 2).",
                    "default": 2,
                },
            },
            "required": ["query"],
        },
        handler=handler,
    )
