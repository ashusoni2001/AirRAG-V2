"""Tests for WhatsApp adapter: message parsing, text splitting, webhook logic."""

import pytest

from airrag.channels.base import MessageType
from airrag.channels.base import split_text as _split_text
from airrag.channels.whatsapp.adapter import WhatsAppAdapter


# ── Sample Payloads ──────────────────────────────────────────────────────

TEXT_PAYLOAD = {
    "object": "whatsapp_business_account",
    "entry": [{
        "changes": [{
            "value": {
                "messages": [{
                    "from": "919876543210",
                    "id": "wamid.abc123",
                    "type": "text",
                    "text": {"body": "What is our GST filing for 2021?"},
                }],
                "contacts": [{
                    "profile": {"name": "Rahul"},
                    "wa_id": "919876543210",
                }],
            },
        }],
    }],
}

DOCUMENT_PAYLOAD = {
    "object": "whatsapp_business_account",
    "entry": [{
        "changes": [{
            "value": {
                "messages": [{
                    "from": "919876543210",
                    "id": "wamid.doc456",
                    "type": "document",
                    "document": {
                        "id": "media_id_123",
                        "mime_type": "application/pdf",
                        "filename": "report.pdf",
                        "caption": "Please index this",
                    },
                }],
                "contacts": [{
                    "profile": {"name": "Rahul"},
                    "wa_id": "919876543210",
                }],
            },
        }],
    }],
}

VOICE_PAYLOAD = {
    "object": "whatsapp_business_account",
    "entry": [{
        "changes": [{
            "value": {
                "messages": [{
                    "from": "919876543210",
                    "id": "wamid.voice789",
                    "type": "audio",
                    "audio": {
                        "id": "media_id_voice",
                        "mime_type": "audio/ogg",
                    },
                }],
                "contacts": [{
                    "profile": {"name": "Rahul"},
                }],
            },
        }],
    }],
}

STATUS_UPDATE_PAYLOAD = {
    "object": "whatsapp_business_account",
    "entry": [{
        "changes": [{
            "value": {
                "statuses": [{
                    "id": "wamid.abc",
                    "status": "delivered",
                }],
            },
        }],
    }],
}

EMPTY_PAYLOAD = {"object": "whatsapp_business_account", "entry": []}


# ── Fake config for adapter init ─────────────────────────────────────────

class FakeWAConfig:
    api_version = "v21.0"
    def get_access_token(self): return "fake_token"
    def get_verify_token(self): return "my_verify_token"
    def get_phone_number_id(self): return "123456789"


# ── Tests ─────────────────────────────────────────────────────────────────


class TestParseIncoming:
    @pytest.fixture
    def adapter(self):
        return WhatsAppAdapter(FakeWAConfig())

    @pytest.mark.asyncio
    async def test_parse_text_message(self, adapter):
        msg = await adapter.parse_incoming(TEXT_PAYLOAD)
        assert msg is not None
        assert msg.channel == "whatsapp"
        assert msg.sender_id == "919876543210"
        assert msg.text == "What is our GST filing for 2021?"
        assert msg.message_type == MessageType.TEXT
        assert msg.message_id == "wamid.abc123"
        assert msg.display_name == "Rahul"

    @pytest.mark.asyncio
    async def test_parse_document_message(self, adapter):
        msg = await adapter.parse_incoming(DOCUMENT_PAYLOAD)
        assert msg is not None
        assert msg.message_type == MessageType.DOCUMENT
        assert msg.media_url == "media_id_123"
        assert msg.media_filename == "report.pdf"
        assert msg.media_mime_type == "application/pdf"
        assert msg.text == "Please index this"

    @pytest.mark.asyncio
    async def test_parse_voice_message(self, adapter):
        msg = await adapter.parse_incoming(VOICE_PAYLOAD)
        assert msg is not None
        assert msg.message_type == MessageType.VOICE
        assert msg.media_url == "media_id_voice"

    @pytest.mark.asyncio
    async def test_parse_status_update_returns_none(self, adapter):
        msg = await adapter.parse_incoming(STATUS_UPDATE_PAYLOAD)
        assert msg is None

    @pytest.mark.asyncio
    async def test_parse_empty_entry_returns_none(self, adapter):
        msg = await adapter.parse_incoming(EMPTY_PAYLOAD)
        assert msg is None

    @pytest.mark.asyncio
    async def test_parse_malformed_payload(self, adapter):
        msg = await adapter.parse_incoming({"garbage": True})
        assert msg is None

    @pytest.mark.asyncio
    async def test_parse_empty_dict(self, adapter):
        msg = await adapter.parse_incoming({})
        assert msg is None


class TestSplitText:
    def test_short_text(self):
        chunks = _split_text("Hello", 4096)
        assert chunks == ["Hello"]

    def test_exact_limit(self):
        text = "x" * 4096
        chunks = _split_text(text, 4096)
        assert len(chunks) == 1

    def test_split_at_paragraph(self):
        text = "First paragraph." + "\n\n" + "Second paragraph."
        chunks = _split_text(text, 20)
        assert len(chunks) == 2
        assert chunks[0] == "First paragraph."
        assert chunks[1] == "Second paragraph."

    def test_split_at_sentence(self):
        text = "First sentence. Second sentence. Third sentence."
        chunks = _split_text(text, 35)
        assert len(chunks) >= 2
        assert chunks[0].endswith(".")

    def test_hard_split_no_boundary(self):
        text = "x" * 100
        chunks = _split_text(text, 30)
        assert len(chunks) == 4  # 30+30+30+10
        assert "".join(chunks) == text

    def test_empty_text(self):
        chunks = _split_text("", 4096)
        assert chunks == [""]

    def test_long_rag_response(self):
        # Simulate a RAG response with citations
        paragraphs = [f"Paragraph {i}. " * 20 for i in range(20)]
        text = "\n\n".join(paragraphs)
        chunks = _split_text(text, 4096)
        for chunk in chunks:
            assert len(chunk) <= 4096


class TestAdapterProperties:
    def test_channel_name(self):
        adapter = WhatsAppAdapter(FakeWAConfig())
        assert adapter.channel_name == "whatsapp"
