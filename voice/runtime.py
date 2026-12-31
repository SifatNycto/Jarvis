"""Shared assistant voice loop, wake-word filtering, and barge-in."""

import asyncio
import logging

from core.events import AssistantEvent
from core.orchestrator import Assistant
from voice.audio import AudioInput
from voice.errors import VoiceDependencyError
from voice.hotkey import InterruptHotkey
from voice.stt import SpeechToText
from voice.tts import SpeechSynthesis
from voice.wake_word import WakeWord

logger = logging.getLogger(__name__)


class VoicePipeline:
    def __init__(
        self,
        assistant: Assistant,
        audio: AudioInput,
        stt: SpeechToText,
        tts: SpeechSynthesis,
        wake_word: WakeWord | None = None,
        hotkey: InterruptHotkey | None = None,
    ) -> None:
        self.assistant = assistant
        self.audio = audio
        self.stt = stt
        self.tts = tts
        self.wake_word = wake_word or WakeWord()
        self.hotkey = hotkey
        self._loop: asyncio.AbstractEventLoop | None = None
        self._interrupt = asyncio.Event()

    def interrupt(self) -> None:
        if self._loop:
            self._loop.call_soon_threadsafe(self._interrupt.set)

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        pending_audio: bytes | None = None
        try:
            if self.hotkey:
                if self.hotkey.start():
                    logger.info("Press configured interrupt hotkey to stop speech playback.")
                else:
                    logger.info("Global hotkey unavailable; use Ctrl+C to stop the voice loop.")
            while True:
                await self.assistant.events.publish(
                    AssistantEvent("state", {"state": "listening"})
                )
                audio = pending_audio or await self.audio.capture_utterance()
                pending_audio = None
                if not audio:
                    continue
                transcript = await self.stt.transcribe_bytes(audio)
                if not transcript:
                    continue
                command = self.wake_word.extract_command(transcript)
                if not command:
                    continue
                answer = await self.assistant.respond(command)
                self._interrupt.clear()
                await self.assistant.events.publish(
                    AssistantEvent("state", {"state": "speaking"})
                )
                cancel_capture = asyncio.Event()
                capture_task = asyncio.create_task(
                    self.audio.capture_utterance(
                        on_speech=self._interrupt.set,
                        cancel_event=cancel_capture,
                    )
                )
                try:
                    await self.tts.speak(answer, self._interrupt)
                finally:
                    cancel_capture.set()
                try:
                    pending_audio = await capture_task
                except VoiceDependencyError:
                    raise
                await self.assistant.events.publish(
                    AssistantEvent("state", {"state": "idle"})
                )
        except asyncio.CancelledError:
            self._interrupt.set()
            raise
        finally:
            if self.hotkey:
                self.hotkey.stop()
            await self.stt.close()
            await self.tts.close()
