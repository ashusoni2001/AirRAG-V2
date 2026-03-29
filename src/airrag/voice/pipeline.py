"""Voice pipeline: voice note → ASR → engine → TTS → voice reply.

Integrates with the channel adapter pattern. When a voice message arrives,
the router calls this pipeline instead of sending text directly to the engine.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

# Pre-compiled patterns for TTS text sanitization
_DOWNLOAD_RE = re.compile(r"\[DOWNLOAD:[^\]]+\]")
_CITATION_RE = re.compile(r"\[(\d+)\]")
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_SOURCES_SECTION_RE = re.compile(
    r"\n\s*\*{0,2}Sources:?\*{0,2}\s*\n.*",
    re.DOTALL | re.IGNORECASE,
)
_MD_BOLD_RE = re.compile(r"\*{1,2}([^*]+)\*{1,2}")
_MD_HEADER_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^[\s]*[-*]\s+", re.MULTILINE)


def strip_for_tts(text: str) -> str:
    """Strip markdown, citations, and download markers for clean TTS output.

    Removes formatting that TTS engines read literally (e.g., "asterisk asterisk")
    and drops the Sources section which is meaningless in audio.
    """
    if not text:
        return text

    # Remove [DOWNLOAD:path] markers entirely
    text = _DOWNLOAD_RE.sub("", text)

    # Remove the Sources/References section (everything from "Sources:" to the end)
    text = _SOURCES_SECTION_RE.sub("", text)

    # Convert markdown links [text](url) to just text
    text = _MD_LINK_RE.sub(r"\1", text)

    # Remove citation markers [1], [2], etc.
    text = _CITATION_RE.sub("", text)

    # Convert **bold** and *italic* to plain text
    text = _MD_BOLD_RE.sub(r"\1", text)

    # Remove markdown headers (### Heading → Heading)
    text = _MD_HEADER_RE.sub("", text)

    # Remove bullet markers (- item → item)
    text = _MD_BULLET_RE.sub("", text)

    # Collapse multiple whitespace/newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"  +", " ", text)

    return text.strip()

# Lazy-loaded singletons
_asr = None
_tts = None


def get_asr():
    """Get or create the ASR (Whisper) instance."""
    global _asr
    if _asr is None:
        from airrag.voice.asr import WhisperASR
        _asr = WhisperASR(model_size="small", device="auto")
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

    Automatically strips markdown, citations, and download markers
    so TTS output is clean natural speech.

    Args:
        text: Response text to speak (may contain markdown).
        language: Language code for voice selection.

    Returns:
        Path to the generated MP3 audio file.
        Caller is responsible for cleanup after sending.
    """
    clean_text = strip_for_tts(text)
    if not clean_text:
        clean_text = "I have sent you the information."

    tts = get_tts()
    result = await tts.synthesize(clean_text, language=language)
    return result.audio_path


def cleanup_audio(audio_path: str) -> None:
    """Delete a temporary audio file."""
    Path(audio_path).unlink(missing_ok=True)
