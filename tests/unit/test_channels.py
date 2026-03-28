"""Tests for channel base models and router logic."""

import pytest

from airrag.channels.base import (
    ChannelAdapter,
    IncomingMessage,
    MessageType,
    OutgoingMessage,
)


class TestIncomingMessage:
    def test_text_message(self):
        msg = IncomingMessage(
            channel="whatsapp",
            sender_id="919876543210",
            text="Hello",
            message_type=MessageType.TEXT,
            message_id="msg_001",
        )
        assert msg.channel == "whatsapp"
        assert msg.text == "Hello"
        assert msg.message_type == MessageType.TEXT

    def test_document_message(self):
        msg = IncomingMessage(
            channel="telegram",
            sender_id="12345",
            text="",
            message_type=MessageType.DOCUMENT,
            media_url="https://example.com/doc.pdf",
            media_filename="report.pdf",
            media_mime_type="application/pdf",
        )
        assert msg.message_type == MessageType.DOCUMENT
        assert msg.media_filename == "report.pdf"

    def test_defaults(self):
        msg = IncomingMessage(channel="web", sender_id="user1")
        assert msg.text == ""
        assert msg.message_type == MessageType.TEXT
        assert msg.media_url == ""
        assert msg.raw_payload == {}


class TestOutgoingMessage:
    def test_text_response(self):
        msg = OutgoingMessage(text="Here is your answer.")
        assert msg.text == "Here is your answer."
        assert msg.file_path == ""

    def test_document_response(self):
        msg = OutgoingMessage(
            file_path="/data/docs/report.pdf",
            file_caption="GST Filing 2021",
        )
        assert msg.file_path == "/data/docs/report.pdf"
        assert msg.file_caption == "GST Filing 2021"


class TestMessageType:
    def test_all_types(self):
        assert MessageType.TEXT.value == "text"
        assert MessageType.DOCUMENT.value == "document"
        assert MessageType.IMAGE.value == "image"
        assert MessageType.VOICE.value == "voice"
        assert MessageType.VIDEO.value == "video"


class FakeAdapter(ChannelAdapter):
    """Minimal concrete adapter for testing the ABC."""

    def __init__(self):
        self.sent_texts: list[tuple[str, str]] = []
        self.sent_docs: list[tuple[str, str, str]] = []

    @property
    def channel_name(self) -> str:
        return "fake"

    async def parse_incoming(self, raw_payload: dict) -> IncomingMessage | None:
        text = raw_payload.get("text", "")
        if not text:
            return None
        return IncomingMessage(
            channel="fake",
            sender_id=raw_payload.get("sender", "unknown"),
            text=text,
        )

    async def send_text(self, recipient_id: str, text: str) -> None:
        self.sent_texts.append((recipient_id, text))

    async def send_document(self, recipient_id: str, file_path: str, caption: str = "") -> None:
        self.sent_docs.append((recipient_id, file_path, caption))


class TestChannelAdapterABC:
    @pytest.mark.asyncio
    async def test_fake_adapter_parse(self):
        adapter = FakeAdapter()
        msg = await adapter.parse_incoming({"sender": "user1", "text": "Hi"})
        assert msg is not None
        assert msg.text == "Hi"
        assert msg.channel == "fake"

    @pytest.mark.asyncio
    async def test_fake_adapter_parse_empty(self):
        adapter = FakeAdapter()
        msg = await adapter.parse_incoming({"sender": "user1"})
        assert msg is None

    @pytest.mark.asyncio
    async def test_fake_adapter_send_text(self):
        adapter = FakeAdapter()
        await adapter.send_text("user1", "Hello back")
        assert len(adapter.sent_texts) == 1
        assert adapter.sent_texts[0] == ("user1", "Hello back")

    @pytest.mark.asyncio
    async def test_fake_adapter_send_document(self):
        adapter = FakeAdapter()
        await adapter.send_document("user1", "/tmp/doc.pdf", "Report")
        assert len(adapter.sent_docs) == 1
        assert adapter.sent_docs[0] == ("user1", "/tmp/doc.pdf", "Report")

    def test_channel_name(self):
        adapter = FakeAdapter()
        assert adapter.channel_name == "fake"
