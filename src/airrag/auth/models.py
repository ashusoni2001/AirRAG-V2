"""Auth data models: roles, users, document permissions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Role(str, Enum):
    """User roles. Determines access level."""

    ADMIN = "admin"
    EMPLOYEE = "employee"


@dataclass
class User:
    """A registered user in the system."""

    user_id: str
    role: Role = Role.EMPLOYEE
    display_name: str = ""
    channel: str = ""  # "whatsapp" | "telegram" | "web" | ""
    channel_user_id: str = ""  # phone number, chat_id, etc.
    is_active: bool = True
    created_at: str = ""
    updated_at: str = ""


@dataclass
class DocumentPermission:
    """Per-document download permission for a user."""

    id: int = 0
    user_id: str = ""
    doc_id: int = 0
    can_download: bool = False
    granted_by: str = ""  # admin user_id who granted
    granted_at: str = ""
