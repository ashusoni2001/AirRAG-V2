"""Unified AirRAG launcher — boots ALL channels in one process.

Starts: Gradio UI + FastAPI REST + Telegram polling
All channels share the same ApplicationContext, stores, and engine.

Usage:
    conda activate openrag
    python run.py --provider ollama
    python run.py --provider openai
    python run.py --provider anthropic

Environment variables (set before running):
    TELEGRAM_BOT_TOKEN      — Telegram bot token from BotFather
    AIRRAG_API_KEY          — API key for REST endpoints (optional)
    OPENAI_API_KEY          — OpenAI API key (if using openai provider)
    ANTHROPIC_API_KEY       — Anthropic API key (if using anthropic provider)
    WHATSAPP_ACCESS_TOKEN   — WhatsApp access token (optional, for webhook mode)
"""

import argparse
import asyncio
import logging
import os
import sys
import threading
from pathlib import Path

# Ensure src is on the path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Load .env file (so tokens persist across sessions)
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    with open(_env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if key and value and key not in os.environ:
                # Only set if not already overridden by the shell
                os.environ[key] = value

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("airrag")


async def main(provider: str, no_ui: bool = False, no_telegram: bool = False):
    from airrag.app import ApplicationContext

    ctx = ApplicationContext()
    config_path = Path(__file__).parent / "airrag.toml"

    # ── Start Telegram polling bot FIRST ─────────────────────────────────
    # Must initialize before Ollama/httpx clients — python-telegram-bot's
    # httpx TLS handshake fails if a plain HTTP httpx client was created
    # first in the same event loop (SSL context corruption).
    telegram_bot = None
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "")

    if tg_token and not no_telegram:
        try:
            from airrag.channels.telegram.polling import TelegramPollingBot
            telegram_bot = TelegramPollingBot(tg_token, ctx)
            # Pre-initialize the Telegram Application (connects to API)
            # but don't start polling yet — engine isn't ready
            await telegram_bot._app_init()
            log.info("Telegram bot connected (polling starts after engine init)")
        except Exception as e:
            log.error(f"Failed to connect Telegram bot: {e}", exc_info=True)
            telegram_bot = None
    elif no_telegram:
        log.info("Telegram bot disabled via --no-telegram flag")

    # ── Initialize AirRAG ─────────────────────────────────────────────────
    log.info(f"Initializing AirRAG with provider={provider}...")
    status = await ctx.initialize(provider, config_path)
    log.info(f"AirRAG initialized:\n{status}")

    # ── Start Telegram polling (engine is now ready) ──────────────────────
    if telegram_bot:
        try:
            await telegram_bot._start_polling()
            log.info("Telegram bot polling started")
        except Exception as e:
            log.error(f"Failed to start Telegram polling: {e}", exc_info=True)

    # ── Start Gradio UI ───────────────────────────────────────────────────
    gradio_thread = None
    if not no_ui:
        try:
            gradio_thread = _start_gradio_background(ctx)
            log.info("Gradio UI started on http://localhost:7860")
        except Exception as e:
            log.error(f"Failed to start Gradio UI: {e}", exc_info=True)

    # ── Print status ──────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("  AirRAG Enterprise is running!")
    log.info(f"  Default LLM: {provider}")
    if telegram_bot:
        log.info("  Telegram: ACTIVE (polling mode)")
    if gradio_thread:
        log.info("  Web UI:   http://localhost:7860")
    log.info("  REST API: http://localhost:8000 (start uvicorn separately if needed)")
    log.info("")
    log.info("  Channel commands (via Telegram/WhatsApp):")
    log.info("    --provider ollama    Switch this channel to Ollama")
    log.info("    --provider openai    Switch this channel to OpenAI")
    log.info("    --provider anthropic Switch this channel to Anthropic")
    log.info("    --status             Show current status")
    log.info("    --help               Show commands")
    log.info("")
    log.info("  Press Ctrl+C to stop.")
    log.info("=" * 60)

    # ── Keep running ──────────────────────────────────────────────────────
    try:
        while True:
            await asyncio.sleep(1)
    except (KeyboardInterrupt, asyncio.CancelledError):
        log.info("Shutting down...")
    finally:
        if telegram_bot:
            await telegram_bot.stop()
        await ctx.shutdown()
        log.info("Shutdown complete.")


def _start_gradio_background(ctx) -> threading.Thread:
    """Start Gradio UI in a background thread (non-blocking).

    The Gradio app is built by ui.app.build_ui() and uses a module-level
    `ctx` (ApplicationContext) for all operations. We inject our shared
    context before building the UI so all channels share one engine.
    """
    def _run_gradio():
        try:
            # Add ui/ to path so we can import ui.app
            ui_dir = str(Path(__file__).parent / "ui")
            if ui_dir not in sys.path:
                sys.path.insert(0, str(Path(__file__).parent))

            import ui.app as ui_module
            # Inject our shared ApplicationContext
            ui_module.ctx = ctx
            # Build and launch the Gradio app
            app = ui_module.build_ui()
            allowed = ui_module._collect_allowed_paths()
            app.launch(
                server_name="0.0.0.0",
                server_port=7860,
                share=False,
                allowed_paths=allowed,
                prevent_thread_lock=True,
                quiet=True,
            )
        except Exception as e:
            log.error(f"Gradio error: {e}", exc_info=True)

    thread = threading.Thread(target=_run_gradio, daemon=True, name="gradio-ui")
    thread.start()
    return thread


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AirRAG Enterprise — unified launcher for all channels",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --provider ollama          Start with Ollama (local)
  python run.py --provider openai          Start with OpenAI GPT-4o
  python run.py --provider anthropic       Start with Claude
  python run.py --provider ollama --no-ui  Telegram only (no Gradio)
        """,
    )
    parser.add_argument(
        "--provider", default="ollama",
        choices=["openai", "anthropic", "ollama", "local"],
        help="Default LLM provider (channels can override via --provider command)",
    )
    parser.add_argument(
        "--no-ui", action="store_true",
        help="Don't start Gradio web UI",
    )
    parser.add_argument(
        "--no-telegram", action="store_true",
        help="Don't start Telegram bot",
    )
    args = parser.parse_args()

    asyncio.run(main(args.provider, no_ui=args.no_ui, no_telegram=args.no_telegram))
