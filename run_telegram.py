"""Run AirRAG with Telegram bot (polling mode — no webhook, no ngrok).

Usage:
    conda activate openrag
    set TELEGRAM_BOT_TOKEN=your_token_here
    python run_telegram.py --provider ollama
"""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

# Ensure src is on the path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Load .env file
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    with open(_env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if key and value and key not in os.environ:
                os.environ[key] = value

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("airrag.telegram")


async def main(provider: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if not token:
        print("ERROR: Set TELEGRAM_BOT_TOKEN environment variable")
        print("  PowerShell: $env:TELEGRAM_BOT_TOKEN = 'your_token'")
        print("  CMD:        set TELEGRAM_BOT_TOKEN=your_token")
        sys.exit(1)

    # Initialize AirRAG
    from airrag.app import ApplicationContext

    ctx = ApplicationContext()
    config_path = Path(__file__).parent / "airrag.toml"

    log.info(f"Initializing AirRAG with provider={provider}...")
    status = await ctx.initialize(provider, config_path)
    log.info(f"AirRAG initialized:\n{status}")

    # Start Telegram polling bot
    from airrag.channels.telegram.polling import TelegramPollingBot

    bot = TelegramPollingBot(token, ctx)
    await bot.start()

    log.info("=" * 50)
    log.info("AirRAG Telegram Bot is running!")
    log.info("Open Telegram and message your bot.")
    log.info("Press Ctrl+C to stop.")
    log.info("=" * 50)

    # Keep running until Ctrl+C
    try:
        while True:
            await asyncio.sleep(1)
    except (KeyboardInterrupt, asyncio.CancelledError):
        log.info("Shutting down...")
    finally:
        await bot.stop()
        await ctx.shutdown()
        log.info("Shutdown complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AirRAG with Telegram bot")
    parser.add_argument(
        "--provider",
        default="ollama",
        choices=["openai", "anthropic", "ollama", "local"],
        help="LLM provider (default: ollama)",
    )
    args = parser.parse_args()

    asyncio.run(main(args.provider))
