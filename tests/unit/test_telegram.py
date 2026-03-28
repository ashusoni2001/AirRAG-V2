"""Tests for Telegram adapter: message parsing."""

import pytest

from airrag.channels.base import MessageType
from airrag.channels.base import split_text as _split_text
from airrag.channels.telegram.adapter import TelegramAdapter


TEXT_UPDATE = {
    "update_id": 123456,
    "message": {
        "message_id": 789,
        "from": {"id": 111, "first_name": "Rahul", "last_name": "Sharma"},
        "chat": {"id": 111},
        "text": "What properties are available in Bandra?",
    },
}

DOCUMENT_UPDATE = {
    "update_id": 123457,
    "message": {
        "message_id": 790,
        "from": {"id": 111, "first_name": "Rahul"},
        "chat": {"id": 111},
        "document": {
            "file_id": "BQACAgIAAx...",
            "file_name": "gst_2021.pdf",
            "mime_type": "application/pdf",
        },
        "caption": "Please index this",
    },
}

VOICE_UPDATE = {
    "update_id": 123458,
    "message": {
        "message_id": 791,
        "from": {"id": 111, "first_name": "Rahul"},
        "chat": {"id": 111},
        "voice": {
            "file_id": "AwACAgIAAx...",
            "mime_type": "audio/ogg",
            "duration": 5,
        },
    },
}

PHOTO_UPDATE = {
    "update_id": 123459,
    "message": {
        "message_id": 792,
        "from": {"id": 111, "first_name": "Rahul"},
        "chat": {"id": 111},
        "photo": [
            {"file_id": "small_id", "width": 90, "height": 90},
            {"file_id": "large_id", "width": 800, "height": 600},
        ],
        "caption": "What building is this?",
    },
}

CALLBACK_QUERY = {
    "update_id": 123460,
    "callback_query": {"id": "abc", "data": "button_1"},
}

EMPTY_UPDATE = {"update_id": 123461}


class FakeTGConfig:
    enabled = True
    def get_bot_token(self): return "fake_bot_token"


class TestParseIncoming:
    @pytest.fixture
    def adapter(self):
        return TelegramAdapter(FakeTGConfig())

    @pytest.mark.asyncio
    async def test_parse_text(self, adapter):
        msg = await adapter.parse_incoming(TEXT_UPDATE)
        assert msg is not None
        assert msg.channel == "telegram"
        assert msg.sender_id == "111"
        assert msg.text == "What properties are available in Bandra?"
        assert msg.message_type == MessageType.TEXT
        assert msg.display_name == "Rahul Sharma"

    @pytest.mark.asyncio
    async def test_parse_document(self, adapter):
        msg = await adapter.parse_incoming(DOCUMENT_UPDATE)
        assert msg is not None
        assert msg.message_type == MessageType.DOCUMENT
        assert msg.media_filename == "gst_2021.pdf"
        assert msg.text == "Please index this"

    @pytest.mark.asyncio
    async def test_parse_voice(self, adapter):
        msg = await adapter.parse_incoming(VOICE_UPDATE)
        assert msg is not None
        assert msg.message_type == MessageType.VOICE
        assert msg.media_url == "AwACAgIAAx..."

    @pytest.mark.asyncio
    async def test_parse_photo_takes_largest(self, adapter):
        msg = await adapter.parse_incoming(PHOTO_UPDATE)
        assert msg is not None
        assert msg.message_type == MessageType.IMAGE
        assert msg.media_url == "large_id"
        assert msg.text == "What building is this?"

    @pytest.mark.asyncio
    async def test_callback_query_returns_none(self, adapter):
        msg = await adapter.parse_incoming(CALLBACK_QUERY)
        assert msg is None

    @pytest.mark.asyncio
    async def test_empty_update_returns_none(self, adapter):
        msg = await adapter.parse_incoming(EMPTY_UPDATE)
        assert msg is None

    @pytest.mark.asyncio
    async def test_malformed_payload(self, adapter):
        msg = await adapter.parse_incoming({"garbage": True})
        assert msg is None


class TestSplitText:
    def test_short(self):
        assert _split_text("hi", 4096) == ["hi"]

    def test_long(self):
        text = "x" * 8000
        chunks = _split_text(text, 4096)
        assert len(chunks) == 2
        assert "".join(chunks) == text


class TestAdapterProperties:
    def test_channel_name(self):
        adapter = TelegramAdapter(FakeTGConfig())
        assert adapter.channel_name == "telegram"
