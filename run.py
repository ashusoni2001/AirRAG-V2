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

# Load .env file (so tokens persist across sessions).
# Hold back HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE — these are set
# conditionally by _preflight_models() depending on whether all required
# models are already cached locally.
_OFFLINE_KEYS = {"HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"}
_held_offline_flags: dict[str, str] = {}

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
            if not key or not value:
                continue
            if key in _OFFLINE_KEYS:
                _held_offline_flags[key] = value
            elif key not in os.environ:
                # Only set if not already overridden by the shell
                os.environ[key] = value

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("airrag")


# ---------------------------------------------------------------------------
# Model lifecycle: preflight cache check (pure filesystem, no HF imports)
# ---------------------------------------------------------------------------
_REQUIRED_MODELS = [
    "models--BAAI--bge-m3",
    "models--BAAI--bge-reranker-v2-m3",
    "models--Systran--faster-whisper-small",
]

_offline_set_at_preflight = False


def _preflight_models() -> bool:
    """Check whether all required HF models are cached on disk.

    Uses ONLY filesystem checks (no huggingface_hub imports) so the offline
    flag decision is made before any HF library caches its value at import.

    Returns True if all models are present and offline flags were applied.
    """
    global _offline_set_at_preflight

    # Resolve the HF cache directory (same logic as huggingface_hub)
    hf_cache = os.environ.get(
        "HF_HUB_CACHE",
        os.path.join(
            os.environ.get("HF_HOME", os.path.join(Path.home(), ".cache", "huggingface")),
            "hub",
        ),
    )
    hf_cache = Path(hf_cache)

    missing = []
    for model_dir_name in _REQUIRED_MODELS:
        snapshots = hf_cache / model_dir_name / "snapshots"
        if not snapshots.is_dir() or not any(snapshots.iterdir()):
            missing.append(model_dir_name)

    if not missing:
        # All cached — activate air-gapped mode immediately
        for key, value in _held_offline_flags.items():
            os.environ[key] = value
        _offline_set_at_preflight = True
        log.info("All models cached — air-gapped mode")
        return True
    else:
        # Leave offline flags UNSET so downloads can proceed
        readable = [m.replace("models--", "").replace("--", "/") for m in missing]
        log.info(
            "Models not yet cached (downloads will happen): %s",
            ", ".join(readable),
        )
        _offline_set_at_preflight = False
        return False


_preflight_models()


async def main(provider: str, no_ui: bool = False, no_telegram: bool = False,
               no_api: bool = False, api_port: int = 8000):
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

    # If offline flags were NOT set during preflight (models were missing and
    # had to be downloaded), activate air-gapped mode now for the rest of the
    # session so no further network calls reach HuggingFace.
    if not _offline_set_at_preflight and _held_offline_flags:
        for key, value in _held_offline_flags.items():
            os.environ[key] = value
        log.info("Post-init: offline flags now active (air-gapped mode)")

    # ── Start Telegram polling (engine is now ready) ──────────────────────
    if telegram_bot:
        try:
            await telegram_bot._start_polling()
            log.info("Telegram bot polling started")
        except Exception as e:
            log.error(f"Failed to start Telegram polling: {e}", exc_info=True)

    # ── Start FastAPI REST API ─────────────────────────────────────────────
    api_thread = None
    if not no_api:
        try:
            api_thread = _start_api_background(ctx, api_port)
            log.info(f"REST API started on http://localhost:{api_port}")
        except Exception as e:
            log.error(f"Failed to start REST API: {e}", exc_info=True)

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
    if not no_api and ctx.config and ctx.config.whatsapp.enabled:
        wa_token = os.environ.get("WHATSAPP_ACCESS_TOKEN", "")
        wa_phone = os.environ.get("WHATSAPP_PHONE_NUMBER_ID", "")
        if wa_token and wa_phone:
            log.info("  WhatsApp: ACTIVE (webhook at /webhooks/whatsapp)")
        else:
            log.warning("  WhatsApp: DISABLED (missing WHATSAPP_ACCESS_TOKEN or WHATSAPP_PHONE_NUMBER_ID)")
    if gradio_thread:
        log.info("  Web UI:   http://localhost:7860")
    if api_thread:
        log.info(f"  REST API: http://localhost:{api_port}")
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


def _start_api_background(ctx, port: int = 8000) -> threading.Thread:
    """Start FastAPI/uvicorn in a background thread (non-blocking).

    Injects the shared ApplicationContext so the REST API, admin endpoints,
    and webhook handlers all share one engine with Telegram and Gradio.
    """
    def _run_api():
        try:
            import uvicorn
            from airrag.api import server as api_module
            # Inject shared ApplicationContext
            api_module.ctx = ctx
            uvicorn.run(
                api_module.app,
                host="0.0.0.0",
                port=port,
                log_level="warning",  # Quiet — main logs come from airrag
            )
        except Exception as e:
            log.error(f"REST API error: {e}", exc_info=True)

    thread = threading.Thread(target=_run_api, daemon=True, name="fastapi")
    thread.start()
    return thread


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
  python run.py --provider ollama              Start everything (Telegram + Gradio + REST API)
  python run.py --provider ollama --no-ui      Telegram + REST API (no Gradio)
  python run.py --provider ollama --no-telegram  Gradio + REST API (no Telegram)
  python run.py --provider ollama --api-port 9000  REST API on custom port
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
    parser.add_argument(
        "--no-api", action="store_true",
        help="Don't start FastAPI REST API server",
    )
    parser.add_argument(
        "--api-port", type=int, default=8000,
        help="Port for the REST API server (default: 8000)",
    )
    args = parser.parse_args()

    asyncio.run(main(
        args.provider,
        no_ui=args.no_ui,
        no_telegram=args.no_telegram,
        no_api=args.no_api,
        api_port=args.api_port,
    ))
