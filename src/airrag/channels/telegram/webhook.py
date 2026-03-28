"""Telegram webhook endpoint for FastAPI.

POST /webhooks/telegram — receives Updates from Telegram Bot API.
Set webhook via: https://api.telegram.org/bot{token}/setWebhook?url={your_url}/webhooks/telegram

Mount via `include_router`.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from typing import TYPE_CHECKING

from fastapi import APIRouter, Request

if TYPE_CHECKING:
    from airrag.channels.router import MessageRouter
    from airrag.channels.telegram.adapter import TelegramAdapter

log = logging.getLogger(__name__)

router = APIRouter(prefix="/webhooks", tags=["telegram"])

_tg_adapter: "TelegramAdapter | None" = None
_msg_router: "MessageRouter | None" = None

_seen_messages: OrderedDict[str, bool] = OrderedDict()
_MAX_SEEN = 5000


def setup_telegram_webhook(
    adapter: "TelegramAdapter",
    msg_router: "MessageRouter",
) -> APIRouter:
    """Wire up the Telegram webhook with runtime dependencies."""
    global _tg_adapter, _msg_router
    _tg_adapter = adapter
    _msg_router = msg_router
    log.info("Telegram webhook configured")
    return router


@router.post("/telegram")
async def receive_telegram_update(request: Request) -> dict:
    """Receive a Telegram Update. ACK immediately, process async."""
    if not _tg_adapter or not _msg_router:
        return {"status": "not_configured"}

    body = await request.json()

    incoming = await _tg_adapter.parse_incoming(body)
    if incoming is None:
        return {"ok": True}

    # Deduplication
    msg_id = incoming.message_id
    if msg_id and msg_id in _seen_messages:
        return {"ok": True}
    if msg_id:
        _seen_messages[msg_id] = True
        if len(_seen_messages) > _MAX_SEEN:
            _seen_messages.popitem(last=False)

    asyncio.create_task(_process_message(incoming))
    return {"ok": True}


async def _process_message(incoming) -> None:
    """Process a Telegram message in the background."""
    try:
        await _msg_router.handle_message(_tg_adapter, incoming)
    except Exception as e:
        log.error(f"Failed to process Telegram message: {e}", exc_info=True)
        try:
            await _tg_adapter.send_text(
                incoming.sender_id,
                "Sorry, something went wrong. Please try again.",
            )
        except Exception:
            log.error("Failed to send error message to Telegram user")
