"""Backward-compatible blocking speech-to-text interface."""

import asyncio
import logging

from config.settings import get_settings
from voice.errors import VoiceDependencyError
from voice.stt import SpeechToText

logger = logging.getLogger(__name__)


def transcribe_audio(audio_path: str) -> str | None:
    async def transcribe() -> str | None:
        recognizer = SpeechToText(get_settings())
        try:
            return await recognizer.transcribe_file(audio_path)
        finally:
            await recognizer.close()

    try:
        return asyncio.run(transcribe())
    except (VoiceDependencyError, RuntimeError, OSError) as exc:
        logger.error("Transcription error: %s", exc)
        return None