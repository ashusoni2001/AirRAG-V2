"""Base channel adapter: defines the contract all channels must implement.

A channel is a transport layer between a user and the engine.
Examples: WhatsApp, Telegram, Web UI.

The adapter handles:
1. Parsing incoming messages into a normalized format
2. Sending responses back in the channel's native format
3. Media handling (download/upload attachments)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


def validate_download_path(
    file_path: str,
    allowed_base: str,
    extra_allowed: list[str] | None = None,
) -> bool:
    """Check if a file path is within an allowed directory.

    Prevents path traversal attacks where an LLM-hallucinated
    [DOWNLOAD:/etc/passwd] marker could serve arbitrary files.

    Args:
        file_path: The path to validate.
        allowed_base: Primary allowed directory (e.g., data/documents).
        extra_allowed: Additional allowed directories (e.g., external data dirs).
    """
    try:
        resolved = str(Path(file_path).resolve())
        allowed_dirs = [str(Path(allowed_base).resolve())]
        for extra in (extra_allowed or []):
            allowed_dirs.append(str(Path(extra).resolve()))
        return any(resolved.startswith(d) for d in allowed_dirs)
    except (ValueError, OSError):
        return False


class MessageType(str, Enum):
    """Type of incoming message."""

    TEXT = "text"
    DOCUMENT = "document"
    IMAGE = "image"
    VOICE = "voice"
    VIDEO = "video"


@dataclass
class IncomingMessage:
    """Normalized message from any channel.

    Every channel adapter must parse its raw payload into this format.
    """

    channel: str  # "whatsapp" | "telegram" | "web"
    sender_id: str  # channel-specific user ID (phone, chat_id, etc.)
    text: str = ""  # message text (empty for pure media)
    message_type: MessageType = MessageType.TEXT
    message_id: str = ""  # channel-specific message ID (for dedup)
    media_url: str = ""  # URL to download media (voice, image, document)
    media_mime_type: str = ""  # e.g. "audio/ogg", "application/pdf"
    media_filename: str = ""  # original filename for documents
    display_name: str = ""  # sender's display name if available
    raw_payload: dict = field(default_factory=dict)  # original payload for debugging


@dataclass
class OutgoingMessage:
    """Normalized response to send back to a channel."""

    text: str = ""
    file_path: str = ""  # local path to send as document
    file_caption: str = ""  # caption for document attachment


class ChannelAdapter(ABC):
    """Abstract base for all channel adapters.

    Subclasses implement channel-specific parsing and sending.
    The router calls these methods — adapters don't call the engine directly.
    """

    @property
    @abstractmethod
    def channel_name(self) -> str:
        """Return the channel identifier (e.g., 'whatsapp', 'telegram')."""
        ...

    @abstractmethod
    async def parse_incoming(self, raw_payload: dict) -> IncomingMessage | None:
        """Parse a raw webhook/request payload into an IncomingMessage.

        Returns None if the payload is not a user message (e.g., status update,
        delivery receipt, verification challenge).
        """
        ...

    @abstractmethod
    async def send_text(self, recipient_id: str, text: str) -> None:
        """Send a text message to a user."""
        ...

    @abstractmethod
    async def send_document(
        self, recipient_id: str, file_path: str, caption: str = "",
    ) -> None:
        """Send a document/file to a user."""
        ...

    async def send_audio(
        self, recipient_id: str, audio_path: str, caption: str = "",
    ) -> None:
        """Send an audio file as a playable voice message. Default: falls back to send_document."""
        await self.send_document(recipient_id, audio_path, caption)

    async def download_media(self, media_url: str) -> bytes:
        """Download media from the channel (voice notes, images, documents).

        Default: fetch via httpx. Override for channel-specific media APIs.
        """
        import httpx

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.get(media_url)
            resp.raise_for_status()
            return resp.content


def split_text(text: str, max_length: int) -> list[str]:
    """Split text into chunks respecting the max length.

    Tries to split at paragraph boundaries, then sentence boundaries,
    then hard-splits at max_length.
    """
    if len(text) <= max_length:
        return [text]

    chunks = []
    remaining = text

    while remaining:
        if len(remaining) <= max_length:
            chunks.append(remaining)
            break

        # Try to find a paragraph break within the limit
        split_pos = remaining.rfind("\n\n", 0, max_length)
        if split_pos > max_length // 2:
            chunks.append(remaining[:split_pos].rstrip())
            remaining = remaining[split_pos:].lstrip()
            continue

        # Try sentence break
        split_pos = remaining.rfind(". ", 0, max_length)
        if split_pos > max_length // 2:
            chunks.append(remaining[: split_pos + 1])
            remaining = remaining[split_pos + 2 :].lstrip()
            continue

        # Hard split
        chunks.append(remaining[:max_length])
        remaining = remaining[max_length:]

    return chunks
