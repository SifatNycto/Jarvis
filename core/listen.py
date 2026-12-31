"""Backward-compatible blocking microphone recorder."""

import asyncio
import logging
from pathlib import Path

from voice.audio import AudioInput
from voice.errors import VoiceDependencyError

logger = logging.getLogger(__name__)


def record_audio(filename: str = "output.wav", duration: int = 5) -> str | None:
    async def record() -> bytes | None:
        return await AudioInput(max_utterance_seconds=duration).capture_utterance()

    try:
        audio = asyncio.run(record())
        return AudioInput.save_wav(audio, Path(filename)) if audio else None
    except VoiceDependencyError as exc:
        logger.error("%s", exc)
        return None