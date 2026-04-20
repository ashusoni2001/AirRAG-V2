"""WhatsApp channel adapter via Meta Cloud API.

Handles:
- Parsing incoming webhook payloads into IncomingMessage
- Sending text responses (with 4096 char splitting)
- Sending documents as attachments
- Downloading media (voice notes, images, documents)

Meta Cloud API docs: https://developers.facebook.com/docs/whatsapp/cloud-api
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import httpx

from airrag.channels.base import ChannelAdapter, IncomingMessage, MessageType, split_text

if TYPE_CHECKING:
    from airrag.config import WhatsAppConfig

log = logging.getLogger(__name__)

# WhatsApp text message limit
MAX_TEXT_LENGTH = 4096

# Map MIME types to MessageType
_MIME_TO_TYPE = {
    "audio/ogg": MessageType.VOICE,
    "audio/mpeg": MessageType.VOICE,
    "audio/mp4": MessageType.VOICE,
    "image/jpeg": MessageType.IMAGE,
    "image/png": MessageType.IMAGE,
    "image/webp": MessageType.IMAGE,
    "video/mp4": MessageType.VIDEO,
}


class WhatsAppAdapter(ChannelAdapter):
    """WhatsApp Business Cloud API adapter."""

    def __init__(self, config: "WhatsAppConfig"):
        self._config = config
        self._api_base = f"https://graph.facebook.com/{config.api_version}"
        self._client: httpx.AsyncClient | None = None

    @property
    def channel_name(self) -> str:
        return "whatsapp"

    async def _get_client(self) -> httpx.AsyncClient:
        """Lazy-init httpx client with auth headers."""
        if self._client is None:
            token = self._config.get_access_token()
            if not token:
                raise RuntimeError(
                    "WhatsApp access token not configured. "
                    "Set WHATSAPP_ACCESS_TOKEN env var or whatsapp.access_token in config."
                )
            self._client = httpx.AsyncClient(
                base_url=self._api_base,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                timeout=httpx.Timeout(30.0, connect=10.0),
            )
        return self._client

    async def close(self) -> None:
        """Close the httpx client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    # ── Parse Incoming ────────────────────────────────────────────────────

    async def parse_incoming(self, raw_payload: dict) -> IncomingMessage | None:
        """Parse a Meta webhook payload into an IncomingMessage.

        Meta webhook structure:
        {
            "object": "whatsapp_business_account",
            "entry": [{
                "changes": [{
                    "value": {
                        "messages": [{
                            "from": "919876543210",
                            "id": "wamid.xxx",
                            "type": "text",
                            "text": {"body": "Hello"}
                        }],
                        "contacts": [{
                            "profile": {"name": "John"},
                            "wa_id": "919876543210"
                        }]
                    }
                }]
            }]
        }

        Returns None for non-message webhooks (status updates, delivery receipts).
        """
        try:
            entry = raw_payload.get("entry", [])
            if not entry:
                return None

            changes = entry[0].get("changes", [])
            if not changes:
                return None

            value = changes[0].get("value", {})
            messages = value.get("messages", [])
            if not messages:
                return None  # Status update, not a user message

            msg = messages[0]
            contacts = value.get("contacts", [{}])
            profile_name = ""
            if contacts:
                profile_name = contacts[0].get("profile", {}).get("name", "")

            sender_id = msg.get("from", "")
            message_id = msg.get("id", "")
            msg_type = msg.get("type", "text")

            # Parse based on message type
            if msg_type == "text":
                return IncomingMessage(
                    channel="whatsapp",
                    sender_id=sender_id,
                    text=msg.get("text", {}).get("body", ""),
                    message_type=MessageType.TEXT,
                    message_id=message_id,
                    display_name=profile_name,
                    raw_payload=raw_payload,
                )

            elif msg_type == "document":
                doc = msg.get("document", {})
                return IncomingMessage(
                    channel="whatsapp",
                    sender_id=sender_id,
                    text=doc.get("caption", ""),
                    message_type=MessageType.DOCUMENT,
                    message_id=message_id,
                    media_url=doc.get("id", ""),  # Media ID, not URL — need to resolve
                    media_mime_type=doc.get("mime_type", ""),
                    media_filename=doc.get("filename", "document"),
                    display_name=profile_name,
                    raw_payload=raw_payload,
                )

            elif msg_type in ("audio", "voice"):
                audio = msg.get(msg_type, {})
                return IncomingMessage(
                    channel="whatsapp",
                    sender_id=sender_id,
                    message_type=MessageType.VOICE,
                    message_id=message_id,
                    media_url=audio.get("id", ""),
                    media_mime_type=audio.get("mime_type", "audio/ogg"),
                    display_name=profile_name,
                    raw_payload=raw_payload,
                )

            elif msg_type == "image":
                image = msg.get("image", {})
                return IncomingMessage(
                    channel="whatsapp",
                    sender_id=sender_id,
                    text=image.get("caption", ""),
                    message_type=MessageType.IMAGE,
                    message_id=message_id,
                    media_url=image.get("id", ""),
                    media_mime_type=image.get("mime_type", "image/jpeg"),
                    display_name=profile_name,
                    raw_payload=raw_payload,
                )

            else:
                log.warning(f"Unsupported WhatsApp message type: {msg_type}")
                return None

        except (KeyError, IndexError, TypeError) as e:
            log.error(f"Failed to parse WhatsApp webhook: {e}")
            return None

    # ── Send Messages ─────────────────────────────────────────────────────

    async def send_text(self, recipient_id: str, text: str) -> None:
        """Send a text message. Splits at 4096 chars if needed."""
        if not text:
            return

        chunks = split_text(text, MAX_TEXT_LENGTH)
        for chunk in chunks:
            await self._send_message(recipient_id, {
                "type": "text",
                "text": {"body": chunk},
            })

    async def send_document(
        self, recipient_id: str, file_path: str, caption: str = "",
    ) -> None:
        """Send a document by first uploading it, then sending the media ID."""
        from pathlib import Path

        media_id = await self._upload_media(file_path)
        if not media_id:
            # Fallback: send caption as text
            await self.send_text(
                recipient_id,
                f"{caption}\n\n(Document upload failed. Please try downloading from the web interface.)",
            )
            return

        # Meta Cloud API: `filename` sets the chat-bubble display name.
        # Without it, WhatsApp renders the file as "Untitled".
        display_name = Path(file_path).name
        payload: dict = {
            "type": "document",
            "document": {
                "id": media_id,
                "filename": display_name,
            },
        }
        # Suppress caption when it duplicates the filename (router passes
        # caption=filename as a legacy workaround for the Untitled bug).
        if caption and caption != display_name:
            payload["document"]["caption"] = caption[:1024]

        await self._send_message(recipient_id, payload)

    async def send_audio(
        self, recipient_id: str, audio_path: str, caption: str = "",
    ) -> None:
        """Send an audio file as a playable voice message via WhatsApp."""
        media_id = await self._upload_media(audio_path)
        if not media_id:
            await self.send_text(recipient_id, f"{caption}\n(Audio upload failed)")
            return
        await self._send_message(recipient_id, {
            "type": "audio",
            "audio": {"id": media_id},
        })

    async def _send_message(self, recipient_id: str, content: dict) -> None:
        """Send a message via Meta Cloud API."""
        client = await self._get_client()
        phone_id = self._config.get_phone_number_id()

        payload = {
            "messaging_product": "whatsapp",
            "to": recipient_id,
            **content,
        }

        try:
            resp = await client.post(
                f"/{phone_id}/messages",
                json=payload,
            )
            resp.raise_for_status()
            log.info(f"Sent WhatsApp message to {recipient_id}: {content.get('type', 'unknown')}")
        except httpx.HTTPStatusError as e:
            log.error(
                f"WhatsApp send failed: {e.response.status_code} "
                f"{e.response.text[:500]}"
            )
            raise

    # ── Media ─────────────────────────────────────────────────────────────

    async def download_media(self, media_id: str) -> bytes:
        """Download media by ID from WhatsApp.

        WhatsApp media download is a 2-step process:
        1. GET /{media_id} → returns JSON with a "url" field
        2. GET {url} with auth header → returns binary content
        """
        client = await self._get_client()

        # Step 1: Get the download URL
        resp = await client.get(f"/{media_id}")
        resp.raise_for_status()
        media_url = resp.json().get("url", "")
        if not media_url:
            raise ValueError(f"No download URL for media {media_id}")

        # Step 2: Download the actual content
        token = self._config.get_access_token()
        async with httpx.AsyncClient(timeout=60.0) as dl_client:
            resp = await dl_client.get(
                media_url,
                headers={"Authorization": f"Bearer {token}"},
            )
            resp.raise_for_status()
            return resp.content

    async def _upload_media(self, file_path: str) -> str | None:
        """Upload a file to WhatsApp and return the media ID."""
        from pathlib import Path
        import mimetypes

        path = Path(file_path)
        if not path.exists():
            log.error(f"File not found for upload: {file_path}")
            return None

        mime_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        phone_id = self._config.get_phone_number_id()
        token = self._config.get_access_token()

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{self._api_base}/{phone_id}/media",
                    headers={"Authorization": f"Bearer {token}"},
                    data={"messaging_product": "whatsapp", "type": mime_type},
                    files={"file": (path.name, path.read_bytes(), mime_type)},
                )
                resp.raise_for_status()
                media_id = resp.json().get("id")
                log.info(f"Uploaded media: {path.name} → {media_id}")
                return media_id
        except Exception as e:
            log.error(f"Failed to upload media {path.name}: {e}")
            return None
