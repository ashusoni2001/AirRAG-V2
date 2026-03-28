"""WhatsApp webhook endpoints for FastAPI.

Two endpoints:
1. GET  /webhooks/whatsapp — verification challenge (Meta checks your server)
2. POST /webhooks/whatsapp — incoming messages (Meta forwards user messages)

Mount these on the main FastAPI app via `include_router`.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
from collections import OrderedDict
from typing import TYPE_CHECKING

from fastapi import APIRouter, Query, Request, Response

if TYPE_CHECKING:
    from airrag.channels.router import MessageRouter
    from airrag.channels.whatsapp.adapter import WhatsAppAdapter
    from airrag.config import WhatsAppConfig

log = logging.getLogger(__name__)

router = APIRouter(prefix="/webhooks", tags=["whatsapp"])

# Module-level references set during setup — avoids circular imports
_wa_config: "WhatsAppConfig | None" = None
_wa_adapter: "WhatsAppAdapter | None" = None
_msg_router: "MessageRouter | None" = None

# Deduplication cache: message_id -> True (bounded LRU)
_seen_messages: OrderedDict[str, bool] = OrderedDict()
_MAX_SEEN = 5000


def setup_whatsapp_webhook(
    config: "WhatsAppConfig",
    adapter: "WhatsAppAdapter",
    msg_router: "MessageRouter",
) -> APIRouter:
    """Wire up the webhook with runtime dependencies. Returns the router."""
    global _wa_config, _wa_adapter, _msg_router
    _wa_config = config
    _wa_adapter = adapter
    _msg_router = msg_router
    log.info("WhatsApp webhook configured")
    return router


@router.get("/whatsapp")
async def verify_webhook(
    hub_mode: str = Query(None, alias="hub.mode"),
    hub_challenge: str = Query(None, alias="hub.challenge"),
    hub_verify_token: str = Query(None, alias="hub.verify_token"),
) -> Response:
    """Handle Meta's webhook verification challenge.

    Meta sends: GET /webhooks/whatsapp?hub.mode=subscribe&hub.challenge=xxx&hub.verify_token=yyy
    We verify the token and echo back the challenge.
    """
    if not _wa_config:
        log.error("WhatsApp webhook not configured")
        return Response(status_code=500, content="Not configured")

    expected_token = _wa_config.get_verify_token()

    if hub_mode == "subscribe" and hmac.compare_digest(hub_verify_token or "", expected_token):
        log.info("WhatsApp webhook verified successfully")
        return Response(content=hub_challenge, media_type="text/plain")

    log.warning(
        f"WhatsApp webhook verification failed: mode={hub_mode}, "
        f"token_match=False"
    )
    return Response(status_code=403, content="Verification failed")


@router.post("/whatsapp")
async def receive_webhook(request: Request) -> dict:
    """Receive incoming WhatsApp messages.

    MUST return 200 within 5 seconds or Meta will retry.
    Processing happens async in the background.
    """
    if not _wa_adapter or not _msg_router:
        return {"status": "not_configured"}

    # Verify Meta signature if app_secret is configured (Fix A5)
    if _wa_config and _wa_config.get_app_secret():
        signature = request.headers.get("X-Hub-Signature-256", "")
        body_bytes = await request.body()
        if not _verify_signature(body_bytes, signature, _wa_config.get_app_secret()):
            log.warning("WhatsApp webhook signature verification failed")
            return Response(status_code=403, content="Invalid signature")
        body = json.loads(body_bytes)
    else:
        body = await request.json()

    # Parse the message
    incoming = await _wa_adapter.parse_incoming(body)
    if incoming is None:
        # Not a user message (status update, delivery receipt, etc.)
        return {"status": "ok"}

    # Deduplication — WhatsApp retries can deliver the same message twice
    msg_id = incoming.message_id
    if msg_id and msg_id in _seen_messages:
        log.debug(f"Duplicate WhatsApp message skipped: {msg_id}")
        return {"status": "ok"}

    # Track message ID (bounded cache)
    if msg_id:
        _seen_messages[msg_id] = True
        if len(_seen_messages) > _MAX_SEEN:
            _seen_messages.popitem(last=False)  # Remove oldest

    # Process async — don't block the webhook response
    asyncio.create_task(
        _process_message(incoming),
    )

    return {"status": "ok"}  # ACK immediately


def _verify_signature(body: bytes, signature: str, secret: str) -> bool:
    """Verify Meta's X-Hub-Signature-256 header against the request body."""
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected)


async def _process_message(incoming) -> None:
    """Process a WhatsApp message in the background."""
    try:
        await _msg_router.handle_message(_wa_adapter, incoming)
    except Exception as e:
        log.error(f"Failed to process WhatsApp message: {e}", exc_info=True)
        # Try to send error message to user
        try:
            await _wa_adapter.send_text(
                incoming.sender_id,
                "Sorry, something went wrong processing your message. Please try again.",
            )
        except Exception:
            log.error("Failed to send error message to WhatsApp user")
