"""Message router: connects channel adapters to the conversation engine.

Flow:
1. Channel adapter parses incoming payload → IncomingMessage
2. Router resolves user (get_or_create) + checks permissions
3. Router calls engine.run_turn() and collects the response
4. Router sends response back via the channel adapter
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from airrag.channels.base import IncomingMessage, MessageType, OutgoingMessage, validate_download_path
from airrag.conversation.engine import EventType

if TYPE_CHECKING:
    from airrag.app import ApplicationContext
    from airrag.channels.base import ChannelAdapter

log = logging.getLogger(__name__)


class MessageRouter:
    """Routes messages from any channel through the engine and back.

    Stateless — all state lives in ApplicationContext.
    """

    def __init__(self, ctx: "ApplicationContext"):
        self._ctx = ctx
        self._adapters: dict[str, ChannelAdapter] = {}

    def register_adapter(self, adapter: "ChannelAdapter") -> None:
        """Register a channel adapter."""
        self._adapters[adapter.channel_name] = adapter
        log.info(f"Registered channel adapter: {adapter.channel_name}")

    def get_adapter(self, channel: str) -> "ChannelAdapter | None":
        return self._adapters.get(channel)

    async def handle_message(
        self, adapter: "ChannelAdapter", incoming: IncomingMessage,
    ) -> None:
        """Process an incoming message end-to-end.

        1. Resolve user
        2. Handle media (document upload) or text query
        3. Call engine
        4. Send response via adapter
        """
        if not self._ctx.initialized:
            await adapter.send_text(
                incoming.sender_id,
                "System is still initializing. Please try again in a moment.",
            )
            return

        # Resolve user (auto-create as employee on first contact)
        user = self._ctx.state_store.get_or_create_user(
            channel=incoming.channel,
            channel_user_id=incoming.sender_id,
            display_name=incoming.display_name,
        )

        log.info(
            f"[{incoming.channel}] Message from {user.user_id} "
            f"(role={user.role.value}): {incoming.text[:100]}"
        )

        # Handle document uploads
        if incoming.message_type == MessageType.DOCUMENT:
            await self._handle_document_upload(adapter, incoming, user)
            return

        # Handle voice messages → ASR → engine → TTS → send audio
        if incoming.message_type == MessageType.VOICE:
            await self._handle_voice_message(adapter, incoming, user)
            return

        # Handle special commands (--provider, --status)
        if incoming.text.strip().startswith("--"):
            response = await self._handle_command(incoming)
            if response:
                await adapter.send_text(incoming.sender_id, response)
            return

        # Handle text messages → engine
        if not incoming.text.strip():
            return  # Skip empty messages

        # Get per-channel LLM (may differ from default)
        llm = await self._ctx.get_llm_for_channel(incoming.channel)
        response_text = await self._run_engine(user.user_id, incoming.text, llm_override=llm)
        await self._deliver_response(adapter, incoming.sender_id, response_text)

    async def _deliver_response(
        self, adapter: "ChannelAdapter", recipient_id: str, response_text: str,
    ) -> None:
        """Send response to user. Detects [DOWNLOAD:path] markers and sends files."""
        import re

        # Extract download markers: [DOWNLOAD:/path/to/file]
        download_pattern = re.compile(r"\[DOWNLOAD:(.+?)\]")
        downloads = download_pattern.findall(response_text)

        # Remove download markers from text and send the text
        clean_text = download_pattern.sub("", response_text).strip()
        if clean_text:
            await adapter.send_text(recipient_id, clean_text)

        # Send each file as a document attachment (only from allowed directory)
        documents_dir = self._ctx.config.storage.documents_dir
        extra_dirs = self._ctx.knowledge_store.get_document_dirs() if self._ctx.knowledge_store else []
        for file_path in downloads:
            from pathlib import Path
            if not validate_download_path(file_path, documents_dir, extra_allowed=extra_dirs):
                log.warning(f"Blocked download outside documents dir: {file_path}")
                continue
            if Path(file_path).exists():
                filename = Path(file_path).name
                await adapter.send_document(recipient_id, file_path, caption=filename)
            else:
                log.warning(f"Download file not found: {file_path}")

    async def _handle_command(self, incoming: IncomingMessage) -> str:
        """Handle special commands (--provider, --status)."""
        text = incoming.text.strip()

        # --provider <name>  — switch LLM provider for this channel
        if text.startswith("--provider"):
            parts = text.split(maxsplit=1)
            if len(parts) < 2:
                current = self._ctx.get_channel_provider(incoming.channel)
                return (
                    f"Current provider for {incoming.channel}: **{current}**\n\n"
                    f"Usage: `--provider ollama` or `--provider openai` or `--provider anthropic`"
                )
            provider = parts[1].strip().lower()
            return self._ctx.set_channel_provider(incoming.channel, provider)

        # --status  — show system status
        if text.startswith("--status"):
            current = self._ctx.get_channel_provider(incoming.channel)
            tools = ", ".join(t.name for t in self._ctx.engine.available_tools) if self._ctx.engine else "none"
            docs = len(self._ctx.knowledge_store.list_documents()) if self._ctx.knowledge_store else 0
            return (
                f"**AirRAG Status**\n"
                f"Channel: {incoming.channel}\n"
                f"Provider: {current}\n"
                f"Tools: {tools}\n"
                f"Documents: {docs}"
            )

        # --help
        if text.startswith("--help"):
            return (
                "**Commands:**\n"
                "`--provider <name>` — Switch LLM (ollama/openai/anthropic/local)\n"
                "`--status` — Show system status\n"
                "`--help` — Show this help"
            )

        return f"Unknown command: `{text}`. Try `--help`."

    async def _run_engine(self, user_id: str, message: str, llm_override=None) -> str:
        """Run a message through the conversation engine. Returns response text."""
        engine = self._ctx.engine
        if not engine:
            return "System is not initialized. Please contact admin."

        # Use a deterministic session per user (one ongoing session per channel user)
        session_id = f"channel_{user_id}"

        final_response = ""
        try:
            async for event in engine.run_turn(session_id, user_id, message, llm_override=llm_override):
                if event.type == EventType.RESPONSE:
                    final_response = event.data
                elif event.type == EventType.ERROR:
                    log.error(f"Engine error for {user_id}: {event.data}")
                    final_response = "Sorry, something went wrong. Please try again."
        except Exception as e:
            log.error(f"Engine exception for {user_id}: {e}", exc_info=True)
            final_response = "Sorry, an internal error occurred. Please try again."

        return final_response or "I wasn't able to generate a response. Please try again."

    async def _handle_voice_message(
        self,
        adapter: "ChannelAdapter",
        incoming: IncomingMessage,
        user,
    ) -> None:
        """Handle a voice note: ASR → engine → TTS → send audio reply."""
        try:
            from airrag.voice.pipeline import (
                cleanup_audio,
                generate_voice_reply,
                process_voice_message,
            )
        except ImportError:
            await adapter.send_text(
                incoming.sender_id,
                "Voice support is not available. Please send a text message instead.\n"
                "(Install faster-whisper and edge-tts for voice support)",
            )
            return

        # Step 1: Download voice note
        if not incoming.media_url:
            await adapter.send_text(incoming.sender_id, "Could not process voice message.")
            return

        try:
            audio_bytes = await adapter.download_media(incoming.media_url)
        except Exception as e:
            log.error(f"Failed to download voice note: {e}")
            await adapter.send_text(incoming.sender_id, "Failed to download voice message.")
            return

        # Step 2: Transcribe
        try:
            text, language = await process_voice_message(audio_bytes)
        except Exception as e:
            log.error(f"ASR failed: {e}", exc_info=True)
            await adapter.send_text(incoming.sender_id, "Failed to transcribe voice message.")
            return

        if not text.strip():
            await adapter.send_text(incoming.sender_id, "Could not understand the voice message. Please try again.")
            return

        log.info(f"Voice transcription: lang={language}, text={text[:100]}")

        # Step 3: Send transcription as text (so user sees what was understood)
        await adapter.send_text(
            incoming.sender_id,
            f"_{text}_",  # Italic markdown to show transcription
        )

        # Step 4: Run through engine
        response_text = await self._run_engine(user.user_id, text)

        # Step 5: Send text response
        await self._deliver_response(adapter, incoming.sender_id, response_text)

        # Step 6: Generate and send voice reply
        audio_path = None
        try:
            audio_path = await generate_voice_reply(response_text, language=language)
            # Send as playable audio via the channel
            await adapter.send_audio(
                incoming.sender_id, audio_path, caption="Voice reply",
            )
        except Exception as e:
            log.warning(f"TTS failed, text response already sent: {e}")
        finally:
            if audio_path:
                cleanup_audio(audio_path)

    async def _handle_document_upload(
        self,
        adapter: "ChannelAdapter",
        incoming: IncomingMessage,
        user,
    ) -> None:
        """Handle a document sent by a user via messaging channel."""
        from airrag.auth.permissions import can_upload

        if not can_upload(user):
            await adapter.send_text(
                incoming.sender_id,
                "You don't have permission to upload documents. Please contact your admin.",
            )
            return

        # Download the file
        if not incoming.media_url:
            await adapter.send_text(
                incoming.sender_id,
                "Could not process the document. Please try again.",
            )
            return

        try:
            media_bytes = await adapter.download_media(incoming.media_url)
        except Exception as e:
            log.error(f"Failed to download media: {e}")
            await adapter.send_text(
                incoming.sender_id,
                "Failed to download the document. Please try again.",
            )
            return

        # Save to temp file and index
        import tempfile
        from pathlib import Path

        filename = incoming.media_filename or "uploaded_document"
        suffix = Path(filename).suffix or ".pdf"
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix, prefix="airrag_upload_",
        ) as tmp:
            tmp.write(media_bytes)
            tmp_path = tmp.name

        try:
            indexer = self._ctx.indexer
            if not indexer:
                await adapter.send_text(incoming.sender_id, "Indexer not available.")
                return

            doc = await self._index_document(tmp_path, filename)
            await adapter.send_text(
                incoming.sender_id,
                f"Document indexed: **{filename}**\n"
                f"Pages: {doc.num_pages}, Chunks: {doc.num_chunks}\n\n"
                f"You can now ask questions about this document.",
            )
        except Exception as e:
            log.error(f"Failed to index document: {e}", exc_info=True)
            await adapter.send_text(
                incoming.sender_id,
                f"Failed to index document: {str(e)[:200]}",
            )
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    async def _index_document(self, file_path: str, filename: str):
        """Index a document via the existing indexer. Returns a Document."""
        import asyncio
        from pathlib import Path

        indexer = self._ctx.indexer

        # Indexer.index_document expects Path, not str
        doc = await asyncio.to_thread(indexer.index_document, Path(file_path))
        return doc
