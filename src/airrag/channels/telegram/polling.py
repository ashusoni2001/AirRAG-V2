"""Telegram polling mode — no webhook, no public URL needed.

Uses python-telegram-bot's built-in polling to pull messages from Telegram.
This is the simplest way to run the Telegram bot locally.

Usage:
    from airrag.channels.telegram.polling import TelegramPollingBot
    bot = TelegramPollingBot(token, app_ctx)
    await bot.start()  # starts polling in background
    await bot.stop()   # graceful shutdown
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from airrag.channels.base import IncomingMessage, MessageType, split_text

if TYPE_CHECKING:
    from airrag.app import ApplicationContext

log = logging.getLogger(__name__)

TG_MAX_LEN = 4096


class TelegramPollingBot:
    """Telegram bot using polling mode (no webhook needed).

    Handles:
    - Text messages → engine → reply
    - Document uploads → index → confirm
    - Voice notes → ASR → engine → TTS → reply (if voice deps installed)
    - /start and /status commands
    """

    def __init__(self, token: str, ctx: "ApplicationContext"):
        self._token = token
        self._ctx = ctx
        self._app: Application | None = None
        self._start_time = time.monotonic()

    async def start(self) -> None:
        """Full start: build, connect, register handlers, start polling."""
        await self._app_init()
        await self._start_polling()

    async def _app_init(self) -> None:
        """Phase 1: Build app and connect to Telegram API (TLS handshake).

        Must be called BEFORE any plain HTTP httpx clients (Ollama)
        are created — otherwise TLS context gets corrupted.
        """
        self._app = Application.builder().token(self._token).build()

        # Register handlers
        self._app.add_handler(CommandHandler("start", self._on_start))
        self._app.add_handler(CommandHandler("status", self._on_status))
        self._app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self._on_message)
        )
        self._app.add_handler(
            MessageHandler(filters.Document.ALL, self._on_document)
        )
        self._app.add_handler(
            MessageHandler(filters.VOICE | filters.AUDIO, self._on_voice)
        )

        await self._app.initialize()
        log.info(f"Telegram bot connected: @{self._app.bot.username}")

    async def _start_polling(self) -> None:
        """Phase 2: Start polling for messages (call after engine is ready)."""
        if self._app is None:
            raise RuntimeError("Call _app_init() first")
        await self._app.start()
        await self._app.updater.start_polling(drop_pending_updates=True)
        self._start_time = time.monotonic()
        log.info("Telegram polling started")

    async def stop(self) -> None:
        """Graceful shutdown."""
        if self._app is None:
            return
        try:
            if self._app.updater and self._app.updater.running:
                await self._app.updater.stop()
            await self._app.stop()
            await self._app.shutdown()
            log.info("Telegram polling bot stopped")
        except Exception as e:
            log.warning(f"Telegram stop error: {e}")

    # ── Commands ──────────────────────────────────────────────────────────

    async def _on_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        await update.message.reply_text(
            "AirRAG connected. Send me a message or a document."
        )

    async def _on_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        uptime_min = int((time.monotonic() - self._start_time) / 60)
        initialized = "Yes" if self._ctx.initialized else "No"
        tools = ", ".join(t.name for t in self._ctx.engine.available_tools) if self._ctx.engine else "none"
        await update.message.reply_text(
            f"AirRAG Status\n"
            f"Uptime: {uptime_min}m\n"
            f"Initialized: {initialized}\n"
            f"Tools: {tools}"
        )

    # ── Text Messages ─────────────────────────────────────────────────────

    async def _on_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.text or not update.effective_user:
            return

        chat_id = str(update.message.chat_id)
        user_id_str = str(update.effective_user.id)
        text = update.message.text.strip()
        display_name = update.effective_user.first_name or ""

        if not text:
            return

        log.info(f"[telegram] Message from {user_id_str}: {text[:100]}")

        if not self._ctx.initialized:
            await update.message.reply_text(
                "System not initialized yet. Please wait."
            )
            return

        # Handle special commands (--provider, --status, --help)
        if text.startswith("--"):
            response = self._handle_command(text)
            await update.message.reply_text(response)
            return

        # Resolve user
        user = self._ctx.state_store.get_or_create_user(
            channel="telegram",
            channel_user_id=user_id_str,
            display_name=display_name,
        )

        # Get per-channel LLM
        llm = await self._ctx.get_llm_for_channel("telegram")

        # Run through engine
        response = await self._run_engine(user.user_id, text, llm_override=llm)

        # Deliver response (handle [DOWNLOAD:] markers)
        await self._deliver_response(update, response)

    # ── Document Upload ───────────────────────────────────────────────────

    async def _on_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.document or not update.effective_user:
            return

        user_id_str = str(update.effective_user.id)
        display_name = update.effective_user.first_name or ""

        if not self._ctx.initialized:
            await update.message.reply_text("System not initialized.")
            return

        user = self._ctx.state_store.get_or_create_user(
            channel="telegram", channel_user_id=user_id_str, display_name=display_name,
        )

        # Permission check
        from airrag.auth.permissions import can_upload
        if not can_upload(user):
            await update.message.reply_text(
                "You don't have permission to upload documents. Contact your admin."
            )
            return

        # Download file
        doc = update.message.document
        file = await context.bot.get_file(doc.file_id)
        filename = doc.file_name or "document"

        import tempfile
        from pathlib import Path
        suffix = Path(filename).suffix or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            await file.download_to_drive(tmp.name)
            tmp_path = tmp.name

        # Index
        try:
            indexer = self._ctx.indexer
            if not indexer:
                await update.message.reply_text("Indexer not available.")
                return

            indexed_doc = await asyncio.to_thread(indexer.index_document, Path(tmp_path))
            await update.message.reply_text(
                f"Document indexed: {filename}\n"
                f"Pages: {indexed_doc.num_pages}, Chunks: {indexed_doc.num_chunks}"
            )
        except Exception as e:
            log.error(f"Index failed: {e}", exc_info=True)
            await update.message.reply_text(f"Failed to index: {str(e)[:200]}")
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    # ── Voice Messages ────────────────────────────────────────────────────

    async def _on_voice(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.effective_user:
            return

        voice = update.message.voice or update.message.audio
        if not voice:
            return

        user_id_str = str(update.effective_user.id)
        display_name = update.effective_user.first_name or ""

        if not self._ctx.initialized:
            await update.message.reply_text("System not initialized.")
            return

        user = self._ctx.state_store.get_or_create_user(
            channel="telegram", channel_user_id=user_id_str, display_name=display_name,
        )

        try:
            from airrag.voice.pipeline import process_voice_message, generate_voice_reply, cleanup_audio
        except ImportError:
            await update.message.reply_text(
                "Voice support not available. Send a text message instead."
            )
            return

        # Download voice note
        file = await context.bot.get_file(voice.file_id)
        import tempfile
        from pathlib import Path
        with tempfile.NamedTemporaryFile(delete=False, suffix=".ogg") as tmp:
            await file.download_to_drive(tmp.name)
            tmp_path = tmp.name

        try:
            # ASR
            await update.message.reply_text("Transcribing...")
            audio_bytes = Path(tmp_path).read_bytes()
            text, language = await process_voice_message(audio_bytes)

            if not text.strip():
                await update.message.reply_text("Couldn't understand the voice message.")
                return

            await update.message.reply_text(f"_{text}_", parse_mode="Markdown")

            # Engine
            response = await self._run_engine(user.user_id, text)
            await self._deliver_response(update, response)

            # TTS reply
            try:
                audio_path = await generate_voice_reply(response, language=language)
                await update.message.reply_audio(audio=open(audio_path, "rb"))
                cleanup_audio(audio_path)
            except Exception as e:
                log.warning(f"TTS failed: {e}")

        except Exception as e:
            log.error(f"Voice processing failed: {e}", exc_info=True)
            await update.message.reply_text(f"Voice processing error: {str(e)[:200]}")
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    # ── Commands ───────────────────────────────────────────────────────────

    def _handle_command(self, text: str) -> str:
        """Handle --provider, --status, --help commands."""
        if text.startswith("--provider"):
            parts = text.split(maxsplit=1)
            if len(parts) < 2:
                current = self._ctx.get_channel_provider("telegram")
                return (
                    f"Current provider: {current}\n\n"
                    f"Usage: --provider ollama / openai / anthropic / local"
                )
            provider = parts[1].strip().lower()
            return self._ctx.set_channel_provider("telegram", provider)

        if text.startswith("--status"):
            current = self._ctx.get_channel_provider("telegram")
            tools = ", ".join(t.name for t in self._ctx.engine.available_tools) if self._ctx.engine else "none"
            docs = len(self._ctx.knowledge_store.list_documents()) if self._ctx.knowledge_store else 0
            return (
                f"AirRAG Status\n"
                f"Channel: telegram\n"
                f"Provider: {current}\n"
                f"Tools: {tools}\n"
                f"Documents: {docs}"
            )

        if text.startswith("--help"):
            return (
                "Commands:\n"
                "--provider <name> — Switch LLM (ollama/openai/anthropic/local)\n"
                "--status — Show system status\n"
                "--help — Show this help"
            )

        return f"Unknown command: {text}. Try --help"

    # ── Engine ────────────────────────────────────────────────────────────

    async def _run_engine(self, user_id: str, message: str, llm_override=None) -> str:
        """Run message through conversation engine."""
        from airrag.conversation.engine import EventType

        engine = self._ctx.engine
        if not engine:
            return "System not initialized."

        session_id = f"channel_telegram_{user_id}"
        final_response = ""

        try:
            async for event in engine.run_turn(session_id, user_id, message, llm_override=llm_override):
                if event.type == EventType.RESPONSE:
                    final_response = event.data
                elif event.type == EventType.ERROR:
                    final_response = "Something went wrong. Please try again."
        except Exception as e:
            log.error(f"Engine error: {e}", exc_info=True)
            final_response = "An error occurred. Please try again."

        return final_response or "No response generated."

    # ── Response Delivery ─────────────────────────────────────────────────

    async def _deliver_response(self, update: Update, response: str) -> None:
        """Send response, handling [DOWNLOAD:] markers."""
        import re
        from pathlib import Path
        from airrag.channels.base import validate_download_path

        download_pattern = re.compile(r"\[DOWNLOAD:(.+?)\]")
        downloads = download_pattern.findall(response)

        # Send text (strip download markers)
        clean_text = download_pattern.sub("", response).strip()
        if clean_text:
            chunks = split_text(clean_text, TG_MAX_LEN)
            for chunk in chunks:
                try:
                    await update.message.reply_text(chunk, parse_mode="Markdown")
                except Exception:
                    # Markdown failed — retry plain text
                    await update.message.reply_text(chunk)

        # Send files
        documents_dir = self._ctx.config.storage.documents_dir if self._ctx.config else "data/documents"
        for file_path in downloads:
            if not validate_download_path(file_path, documents_dir):
                log.warning(f"Blocked download: {file_path}")
                continue
            if Path(file_path).exists():
                await update.message.reply_document(
                    document=open(file_path, "rb"),
                    filename=Path(file_path).name,
                )
