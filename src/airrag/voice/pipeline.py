"""Voice pipeline: voice note → ASR → engine → TTS → voice reply.

Integrates with the channel adapter pattern. When a voice message arrives,
the router calls this pipeline instead of sending text directly to the engine.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

# Lazy-loaded singletons
_asr = None
_tts = None


def get_asr():
    """Get or create the ASR (Whisper) instance."""
    global _asr
    if _asr is None:
        from airrag.voice.asr import WhisperASR
        _asr = WhisperASR(model_size="base", device="auto")
    return _asr


def get_tts():
    """Get or create the TTS (Edge-TTS) instance."""
    global _tts
    if _tts is None:
        from airrag.voice.tts import EdgeTTS
        _tts = EdgeTTS()
    return _tts


async def process_voice_message(
    audio_bytes: bytes,
    suffix: str = ".ogg",
) -> tuple[str, str]:
    """Transcribe a voice message.

    Args:
        audio_bytes: Raw audio bytes (downloaded from channel).
        suffix: Audio file extension (e.g., ".ogg" for WhatsApp/Telegram).

    Returns:
        (transcribed_text, detected_language)
    """
    asr = get_asr()
    result = await asr.transcribe_bytes_async(audio_bytes, suffix=suffix)
    return result.text, result.language


async def generate_voice_reply(
    text: str,
    language: str = "en",
) -> str:
    """Generate a voice reply from text.

    Args:
        text: Response text to speak.
        language: Language code for voice selection.

    Returns:
        Path to the generated MP3 audio file.
        Caller is responsible for cleanup after sending.
    """
    tts = get_tts()
    result = await tts.synthesize(text, language=language)
    return result.audio_path


def cleanup_audio(audio_path: str) -> None:
    """Delete a temporary audio file."""
    Path(audio_path).unlink(missing_ok=True)
