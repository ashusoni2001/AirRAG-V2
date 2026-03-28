"""Document lookup tool: find and serve documents by name/type.

This tool searches document METADATA (filename, type, pages),
not document CONTENT. Use rag_search for content queries.

Permission-gated: only returns download info if the user has access.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from airrag.auth.models import Role
from airrag.conversation.engine import ToolDef

if TYPE_CHECKING:
    from airrag.store.knowledge_store import KnowledgeStore
    from airrag.store.state_store import StateStore

log = logging.getLogger(__name__)


def _search_documents(
    store: KnowledgeStore, query: str, file_type: str = "",
) -> list[dict]:
    """Search documents by fuzzy matching on filename.

    Returns list of dicts with id, filename, file_type, num_pages, size_bytes, file_path.
    """
    docs = store.list_documents()
    if not docs:
        return []

    query_lower = query.lower()
    query_terms = query_lower.split()

    results = []
    for doc in docs:
        # Filter by file_type if specified
        if file_type and doc.file_type.lower() != file_type.lower():
            continue

        # Score by how many query terms appear in the filename
        filename_lower = doc.filename.lower()
        score = sum(1 for term in query_terms if term in filename_lower)

        # Also check if the full query is a substring
        if query_lower in filename_lower:
            score += 2

        if score > 0:
            file_path = store.get_document_path(doc.filename)
            results.append({
                "id": doc.id,
                "filename": doc.filename,
                "file_type": doc.file_type,
                "num_pages": doc.num_pages,
                "num_chunks": doc.num_chunks,
                "size_bytes": doc.size_bytes,
                "file_path": file_path or "",
                "score": score,
            })

    # Sort by score descending
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def _format_results(
    results: list[dict],
    user_role: str,
    user_has_permissions: dict[int, bool],
) -> str:
    """Format search results into a readable response.

    Includes download info only for documents the user can access.
    """
    if not results:
        return "No documents found matching your query."

    lines = [f"Found {len(results)} document(s):\n"]
    for i, doc in enumerate(results, 1):
        doc_id = doc["id"]
        size_mb = doc["size_bytes"] / (1024 * 1024)
        line = (
            f"**[{i}] {doc['filename']}**\n"
            f"  Type: {doc['file_type'].upper()} | "
            f"Pages: {doc['num_pages']} | "
            f"Size: {size_mb:.1f} MB"
        )

        # Check download permission
        is_admin = user_role == Role.ADMIN.value
        has_perm = user_has_permissions.get(doc_id, False)
        if is_admin or has_perm:
            if doc["file_path"] and Path(doc["file_path"]).exists():
                abs_path = str(Path(doc["file_path"]).resolve()).replace("\\", "/")
                # Channel-agnostic download marker.
                # Web/Gradio: rendered as clickable link
                # WhatsApp/Telegram: router detects [DOWNLOAD:path] and sends as attachment
                line += f"\n  [DOWNLOAD:{abs_path}]"
            else:
                line += "\n  (File not available for download)"
        else:
            line += "\n  (Download requires permission — contact your admin)"

        lines.append(line)

    return "\n\n".join(lines)


def create_document_lookup_tool(
    knowledge_store: KnowledgeStore,
    state_store: StateStore,
) -> ToolDef:
    """Create the document_lookup tool for the agent."""

    async def handler(query: str, file_type: str = "", **kwargs) -> str:
        """Search for documents by name and return metadata + download links."""
        user_id = kwargs.get("_user_id", "default_user")

        # Search documents
        results = _search_documents(knowledge_store, query, file_type)

        if not results:
            return "No documents found matching your query."

        # Get user info for permission check
        user = state_store.get_user(user_id)
        user_role = user.role.value if user else "employee"

        # Batch-check permissions for all found documents
        user_has_permissions: dict[int, bool] = {}
        for doc in results:
            doc_id = doc["id"]
            if user:
                has_perm = (
                    user.role == Role.ADMIN
                    or state_store.has_document_permission(user_id, doc_id)
                )
            else:
                has_perm = False
            user_has_permissions[doc_id] = has_perm

        return _format_results(results, user_role, user_has_permissions)

    return ToolDef(
        name="document_lookup",
        description=(
            "Search for a specific document by name, type, or topic. "
            "Use this when the user wants to FIND or DOWNLOAD a document, "
            "not when they want to ask questions about its content. "
            "Returns document metadata and download link if the user has permission."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Search query — document name, keywords, or description. "
                        "Example: 'GST 2021', 'rental agreement', 'testing manual'."
                    ),
                },
                "file_type": {
                    "type": "string",
                    "description": (
                        "Optional filter by file type: pdf, docx, xlsx, etc."
                    ),
                },
            },
            "required": ["query"],
        },
        handler=handler,
    )
