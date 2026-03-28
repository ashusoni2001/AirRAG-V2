"""Permission checks. Pure logic — no DB access.

All DB lookups happen in the caller (state_store or tool handler).
These functions take already-fetched data and return decisions.
"""

from __future__ import annotations

from airrag.auth.models import Role, User


def can_download(user: User | None, has_doc_permission: bool) -> bool:
    """Check if user can download a specific document.

    Args:
        user: The user requesting download. None = unknown user.
        has_doc_permission: Whether the user has explicit permission
            for this specific document (from document_permissions table).
    """
    if user is None or not user.is_active:
        return False
    if user.role == Role.ADMIN:
        return True
    return has_doc_permission


def can_upload(user: User | None) -> bool:
    """Only admins can upload documents."""
    if user is None or not user.is_active:
        return False
    return user.role == Role.ADMIN


def can_delete_document(user: User | None) -> bool:
    """Only admins can delete documents."""
    if user is None or not user.is_active:
        return False
    return user.role == Role.ADMIN


def can_manage_users(user: User | None) -> bool:
    """Only admins can manage other users (promote, grant permissions)."""
    if user is None or not user.is_active:
        return False
    return user.role == Role.ADMIN
