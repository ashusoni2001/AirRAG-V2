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
    """Search documents by filename match, with semantic fallback via chunk search.

    Strategy:
    1. Filename substring matching (fast, exact)
    2. If no filename match → BM25 search on chunk content, aggregate by doc_id
    3. If still nothing → return all docs as fallback

    Returns list of dicts with id, filename, file_type, num_pages, size_bytes, file_path.
    """
    docs = store.list_documents()
    if not docs:
        return []

    docs_by_id = {doc.id: doc for doc in docs}
    query_lower = query.lower()
    query_terms = query_lower.split()

    # ── Stage 1: Filename matching ────────────────────────────────────────
    results = []
    for doc in docs:
        if file_type and doc.file_type.lower() != file_type.lower():
            continue

        filename_lower = doc.filename.lower()
        score = sum(1 for term in query_terms if term in filename_lower)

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

    if results:
        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    # ── Stage 2: Semantic fallback — search chunks by content ─────────────
    # When the user describes a document by topic ("Korg manual") not filename
    # ("testing.pdf"), search chunk content to find the parent document.
    try:
        chunk_ids = store.search_bm25(query, top_k=20)
        if chunk_ids:
            # Resolve chunk_ids to doc_ids via a single batch query
            chunk_doc_map = store.get_doc_ids_for_chunks(chunk_ids)
            doc_scores: dict[int, int] = {}
            for did in chunk_doc_map.values():
                doc_scores[did] = doc_scores.get(did, 0) + 1

            # Build results from top-scoring documents
            for doc_id, hit_count in sorted(doc_scores.items(), key=lambda x: -x[1]):
                doc = docs_by_id.get(doc_id)
                if not doc:
                    continue
                if file_type and doc.file_type.lower() != file_type.lower():
                    continue
                file_path = store.get_document_path(doc.filename)
                results.append({
                    "id": doc.id,
                    "filename": doc.filename,
                    "file_type": doc.file_type,
                    "num_pages": doc.num_pages,
                    "num_chunks": doc.num_chunks,
                    "size_bytes": doc.size_bytes,
                    "file_path": file_path or "",
                    "score": hit_count,
                    "_semantic": True,
                })
                if len(results) >= 5:
                    break

            if results:
                log.info(f"Semantic doc search: '{query}' → {len(results)} docs via chunk BM25")
                return results
    except Exception as e:
        log.warning(f"Semantic doc search failed: {e}")

    # ── Stage 3: Fallback — list available docs ───────────────────────────
    fallback_docs = docs
    if file_type:
        fallback_docs = [d for d in docs if d.file_type.lower() == file_type.lower()]
    for doc in fallback_docs[:10]:
        file_path = store.get_document_path(doc.filename)
        results.append({
            "id": doc.id,
            "filename": doc.filename,
            "file_type": doc.file_type,
            "num_pages": doc.num_pages,
            "num_chunks": doc.num_chunks,
            "size_bytes": doc.size_bytes,
            "file_path": file_path or "",
            "score": 0,
            "_fallback": True,
        })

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

    is_fallback = any(r.get("_fallback") for r in results)
    is_semantic = any(r.get("_semantic") for r in results)
    has_downloads = False
    if is_fallback:
        lines = [
            "No exact match found for your query. "
            f"Here are the available documents ({len(results)}):\n"
        ]
    elif is_semantic:
        lines = [
            f"Found {len(results)} document(s) matching your description "
            f"(searched by content):\n"
        ]
    else:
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
                has_downloads = True
            else:
                line += "\n  (File not available for download)"
        else:
            line += "\n  (Download requires permission — contact your admin)"

        lines.append(line)

    result = "\n\n".join(lines)

    # Teach the LLM what [DOWNLOAD:] means so it doesn't say "I cannot send files"
    if has_downloads:
        result += (
            "\n\n---\n"
            "NOTE: The [DOWNLOAD:path] markers above will automatically deliver "
            "the file to the user. Tell them the document is being sent along with "
            "its metadata (pages, size). Do NOT say you cannot send files."
        )

    return result


def create_document_lookup_tool(
    knowledge_store: KnowledgeStore,
    state_store: StateStore,
) -> ToolDef:
    """Create the document_lookup tool for the agent."""

    async def handler(query: str, file_type: str = "", **kwargs) -> str:
        """Search for documents by name and return metadata + download links."""
        user_id = kwargs.get("_user_id", "default_user")
        log.info(f"document_lookup: query='{query}', user_id='{user_id}'")

        # Search documents
        results = _search_documents(knowledge_store, query, file_type)

        if not results:
            return "No documents found matching your query."

        # Get user info for permission check
        user = state_store.get_user(user_id)
        user_role = user.role.value if user else "employee"
        log.info(f"document_lookup: user={user_id}, role={user_role}, is_admin={user_role == Role.ADMIN.value}")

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
