"""Text-to-Speech (TTS) via edge-tts.

Edge-TTS uses Microsoft's free online TTS service.
400+ voices, 90+ languages, low latency (<2s).

Requires: pip install edge-tts
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

# Default voices per language (Microsoft Edge TTS)
# Full list: edge-tts --list-voices
_DEFAULT_VOICES = {
    "en": "en-IN-NeerjaNeural",       # Indian English
    "hi": "hi-IN-SwaraNeural",        # Hindi
    "mr": "mr-IN-AarohiNeural",       # Marathi
    "ta": "ta-IN-PallaviNeural",      # Tamil
    "te": "te-IN-ShrutiNeural",       # Telugu
    "bn": "bn-IN-TanishaaNeural",     # Bengali
    "gu": "gu-IN-DhwaniNeural",       # Gujarati
    "kn": "kn-IN-SapnaNeural",        # Kannada
    "ml": "ml-IN-SobhanaNeural",      # Malayalam
    "pa": "pa-IN-GurpreetNeural",     # Punjabi
    "ur": "ur-PK-UzmaNeural",         # Urdu
}

FALLBACK_VOICE = "en-IN-NeerjaNeural"


@dataclass
class TTSResult:
    """Result of text-to-speech synthesis."""

    audio_path: str  # path to generated audio file (MP3)
    voice: str  # voice used
    duration_seconds: float = 0.0


class EdgeTTS:
    """Text-to-speech using Microsoft Edge TTS (free, online)."""

    def __init__(self, default_voice: str | None = None):
        self._default_voice = default_voice

    def get_voice_for_language(self, language_code: str) -> str:
        """Get the best voice for a language code."""
        if self._default_voice:
            return self._default_voice
        # Try exact match, then first 2 chars
        voice = _DEFAULT_VOICES.get(language_code)
        if not voice:
            voice = _DEFAULT_VOICES.get(language_code[:2])
        return voice or FALLBACK_VOICE

    async def synthesize(
        self,
        text: str,
        language: str = "en",
        output_path: str | None = None,
    ) -> TTSResult:
        """Synthesize text to speech. Returns path to MP3 file.

        Args:
            text: Text to speak.
            language: Language code (e.g., "en", "hi", "mr").
            output_path: Optional output path. Auto-generates temp file if None.
        """
        try:
            import edge_tts
        except ImportError:
            raise ImportError(
                "edge-tts is required for voice support. "
                "Install with: pip install edge-tts"
            )

        voice = self.get_voice_for_language(language)

        if output_path is None:
            tmp = tempfile.NamedTemporaryFile(
                delete=False, suffix=".mp3", prefix="airrag_tts_",
            )
            output_path = tmp.name
            tmp.close()

        log.info(f"TTS: voice={voice}, text_len={len(text)}, output={output_path}")

        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_path)

        log.info(f"TTS complete: {output_path}")

        return TTSResult(
            audio_path=output_path,
            voice=voice,
        )

    def cleanup(self, result: TTSResult) -> None:
        """Delete the generated audio file."""
        Path(result.audio_path).unlink(missing_ok=True)
