"""Backward-compatible blocking text-to-speech interface."""

import asyncio
import logging

from config.settings import get_settings
from voice.errors import VoiceDependencyError
from voice.tts import SpeechSynthesis

logger = logging.getLogger(__name__)


def speak(text: str) -> None:
    async def synthesize() -> None:
        speech = SpeechSynthesis(get_settings())
        try:
            await speech.speak(text)
        finally:
            await speech.close()

    try:
        asyncio.run(synthesize())
    except (VoiceDependencyError, RuntimeError) as exc:
        logger.error("TTS error: %s", exc)
