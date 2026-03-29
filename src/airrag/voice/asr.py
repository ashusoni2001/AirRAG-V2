"""Automatic Speech Recognition (ASR) via faster-whisper.

Supports 99 languages. Runs on GPU (CUDA) or CPU.
Returns transcribed text + detected language.

Requires: pip install faster-whisper
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    """Result of speech-to-text transcription."""

    text: str
    language: str  # detected language code (e.g., "en", "hi", "mr")
    duration_seconds: float = 0.0


class WhisperASR:
    """Speech-to-text using faster-whisper (CTranslate2 backend).

    Lazy-loads the model on first use to avoid startup delay.
    """

    def __init__(
        self,
        model_size: str = "base",
        device: str = "auto",
        compute_type: str = "auto",
    ):
        """
        Args:
            model_size: Whisper model size — "tiny", "base", "small", "medium", "large-v3".
                        "base" is ~150MB, good for real-time. "small" is ~500MB, better accuracy.
            device: "auto", "cuda", or "cpu".
            compute_type: "auto", "float16", "int8", "int8_float16".
        """
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model = None
        self._load_lock = threading.Lock()

    def _load_model(self):
        """Lazy-load the Whisper model (thread-safe via double-checked locking)."""
        if self._model is not None:
            return

        with self._load_lock:
            if self._model is not None:
                return  # double-check after acquiring lock
            self._load_model_inner()

    def _load_model_inner(self):
        """Actual model loading (called under lock)."""
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise ImportError(
                "faster-whisper is required for voice support. "
                "Install with: pip install faster-whisper"
            )

        device = self._device
        if device == "auto":
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"

        compute_type = self._compute_type
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        log.info(
            f"Loading Whisper model: size={self._model_size}, "
            f"device={device}, compute_type={compute_type}"
        )
        self._model = WhisperModel(
            self._model_size, device=device, compute_type=compute_type,
        )
        log.info("Whisper model loaded")

    def transcribe(self, audio_path: str | Path) -> TranscriptionResult:
        """Transcribe an audio file to text.

        Supports: WAV, MP3, OGG, M4A, FLAC, WebM (anything ffmpeg can decode).

        Args:
            audio_path: Path to the audio file.

        Returns:
            TranscriptionResult with text, detected language, and duration.
        """
        self._load_model()

        audio_path = str(audio_path)
        log.info(f"Transcribing: {audio_path}")

        segments, info = self._model.transcribe(
            audio_path,
            beam_size=5,
            vad_filter=True,  # Skip silence
        )

        # Collect all segment texts
        text_parts = []
        for segment in segments:
            text_parts.append(segment.text.strip())

        full_text = " ".join(text_parts)
        log.info(
            f"Transcription complete: lang={info.language}, "
            f"prob={info.language_probability:.2f}, "
            f"duration={info.duration:.1f}s, "
            f"text_len={len(full_text)}"
        )

        return TranscriptionResult(
            text=full_text,
            language=info.language,
            duration_seconds=info.duration,
        )

    async def transcribe_async(self, audio_path: str | Path) -> TranscriptionResult:
        """Async wrapper — runs transcription in a thread pool."""
        import asyncio
        return await asyncio.to_thread(self.transcribe, audio_path)

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".ogg") -> TranscriptionResult:
        """Transcribe from raw bytes (e.g., downloaded voice note)."""
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix, prefix="airrag_voice_",
        ) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            return self.transcribe(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    async def transcribe_bytes_async(
        self, audio_bytes: bytes, suffix: str = ".ogg",
    ) -> TranscriptionResult:
        """Async wrapper for transcribe_bytes."""
        import asyncio
        return await asyncio.to_thread(self.transcribe_bytes, audio_bytes, suffix)
