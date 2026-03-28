"""Telegram channel adapter via Bot API.

Uses httpx to call Telegram Bot API directly (no python-telegram-bot dependency).
This keeps the dependency footprint minimal.

Telegram Bot API docs: https://core.telegram.org/bots/api
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from airrag.channels.base import ChannelAdapter, IncomingMessage, MessageType, split_text

if TYPE_CHECKING:
    from airrag.config import TelegramConfig

log = logging.getLogger(__name__)

# Telegram text message limit
MAX_TEXT_LENGTH = 4096


class TelegramAdapter(ChannelAdapter):
    """Telegram Bot API adapter."""

    def __init__(self, config: "TelegramConfig"):
        self._config = config
        self._api_base = f"https://api.telegram.org/bot{config.get_bot_token()}"
        self._client: httpx.AsyncClient | None = None

    @property
    def channel_name(self) -> str:
        return "telegram"

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._api_base,
                timeout=httpx.Timeout(30.0, connect=10.0),
            )
        return self._client

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    # ── Parse Incoming ────────────────────────────────────────────────────

    async def parse_incoming(self, raw_payload: dict) -> IncomingMessage | None:
        """Parse a Telegram Update payload into an IncomingMessage.

        Telegram Update structure:
        {
            "update_id": 123,
            "message": {
                "message_id": 456,
                "from": {"id": 789, "first_name": "John"},
                "chat": {"id": 789},
                "text": "Hello"
            }
        }
        """
        try:
            msg = raw_payload.get("message")
            if not msg:
                # Could be edited_message, callback_query, etc.
                return None

            chat = msg.get("chat", {})
            sender = msg.get("from", {})
            chat_id = str(chat.get("id", ""))
            message_id = str(msg.get("message_id", ""))
            display_name = sender.get("first_name", "")
            if sender.get("last_name"):
                display_name += f" {sender['last_name']}"

            # Text message
            if "text" in msg:
                return IncomingMessage(
                    channel="telegram",
                    sender_id=chat_id,
                    text=msg["text"],
                    message_type=MessageType.TEXT,
                    message_id=message_id,
                    display_name=display_name,
                    raw_payload=raw_payload,
                )

            # Document
            if "document" in msg:
                doc = msg["document"]
                return IncomingMessage(
                    channel="telegram",
                    sender_id=chat_id,
                    text=msg.get("caption", ""),
                    message_type=MessageType.DOCUMENT,
                    message_id=message_id,
                    media_url=doc.get("file_id", ""),
                    media_mime_type=doc.get("mime_type", ""),
                    media_filename=doc.get("file_name", "document"),
                    display_name=display_name,
                    raw_payload=raw_payload,
                )

            # Voice note
            if "voice" in msg:
                voice = msg["voice"]
                return IncomingMessage(
                    channel="telegram",
                    sender_id=chat_id,
                    message_type=MessageType.VOICE,
                    message_id=message_id,
                    media_url=voice.get("file_id", ""),
                    media_mime_type=voice.get("mime_type", "audio/ogg"),
                    display_name=display_name,
                    raw_payload=raw_payload,
                )

            # Photo (take largest)
            if "photo" in msg and msg["photo"]:
                photo = msg["photo"][-1]  # Last = highest resolution
                return IncomingMessage(
                    channel="telegram",
                    sender_id=chat_id,
                    text=msg.get("caption", ""),
                    message_type=MessageType.IMAGE,
                    message_id=message_id,
                    media_url=photo.get("file_id", ""),
                    media_mime_type="image/jpeg",
                    display_name=display_name,
                    raw_payload=raw_payload,
                )

            log.debug(f"Unsupported Telegram message type: {list(msg.keys())}")
            return None

        except (KeyError, IndexError, TypeError) as e:
            log.error(f"Failed to parse Telegram update: {e}")
            return None

    # ── Send Messages ─────────────────────────────────────────────────────

    async def send_text(self, recipient_id: str, text: str) -> None:
        """Send a text message. Splits at 4096 chars if needed."""
        if not text:
            return

        client = await self._get_client()
        chunks = split_text(text, MAX_TEXT_LENGTH)
        for chunk in chunks:
            resp = await client.post("/sendMessage", json={
                "chat_id": recipient_id,
                "text": chunk,
                "parse_mode": "Markdown",
            })
            # Fallback to plain text if Markdown parsing fails (unbalanced *, _, etc.)
            if resp.status_code == 400:
                resp = await client.post("/sendMessage", json={
                    "chat_id": recipient_id,
                    "text": chunk,
                })
            if resp.status_code != 200:
                log.error(f"Telegram sendMessage failed: {resp.status_code} {resp.text[:300]}")

    async def send_document(
        self, recipient_id: str, file_path: str, caption: str = "",
    ) -> None:
        """Send a document as a file attachment."""
        path = Path(file_path)
        if not path.exists():
            log.error(f"File not found for Telegram send: {file_path}")
            return

        client = await self._get_client()
        resp = await client.post(
            "/sendDocument",
            data={"chat_id": recipient_id, "caption": caption[:1024]},
            files={"document": (path.name, path.read_bytes())},
        )
        if resp.status_code != 200:
            log.error(f"Telegram sendDocument failed: {resp.status_code} {resp.text[:300]}")

    async def send_audio(
        self, recipient_id: str, audio_path: str, caption: str = "",
    ) -> None:
        """Send an audio file as a playable voice message via Telegram."""
        path = Path(audio_path)
        if not path.exists():
            return

        client = await self._get_client()
        resp = await client.post(
            "/sendAudio",
            data={"chat_id": recipient_id, "caption": caption[:1024]},
            files={"audio": (path.name, path.read_bytes())},
        )
        if resp.status_code != 200:
            log.error(f"Telegram sendAudio failed: {resp.status_code}")

    # ── Media Download ────────────────────────────────────────────────────

    async def download_media(self, file_id: str) -> bytes:
        """Download media by file_id from Telegram.

        Two-step: getFile(file_id) -> download from file_path URL.
        """
        client = await self._get_client()

        # Step 1: Get file path
        resp = await client.post("/getFile", json={"file_id": file_id})
        resp.raise_for_status()
        file_path = resp.json().get("result", {}).get("file_path", "")
        if not file_path:
            raise ValueError(f"No file_path for file_id {file_id}")

        # Step 2: Download
        token = self._config.get_bot_token()
        download_url = f"https://api.telegram.org/file/bot{token}/{file_path}"
        async with httpx.AsyncClient(timeout=60.0) as dl_client:
            resp = await dl_client.get(download_url)
            resp.raise_for_status()
            return resp.content
