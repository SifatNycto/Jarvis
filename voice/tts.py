"""Streaming ElevenLabs speech synthesis with a lazy local pyttsx3 fallback."""

import asyncio
from collections.abc import AsyncIterator
from typing import Protocol

import httpx

from config.settings import Settings
from voice.errors import VoiceDependencyError


class AudioPlayer(Protocol):
    async def play_stream(
        self, chunks: AsyncIterator[bytes], stop_event: asyncio.Event
    ) -> None: ...


class SoundDevicePlayer:
    async def play_stream(
        self, chunks: AsyncIterator[bytes], stop_event: asyncio.Event
    ) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise VoiceDependencyError(
                "Audio playback needs sounddevice. Install requirements-voice.txt."
            ) from exc
        stream = sd.RawOutputStream(samplerate=16000, channels=1, dtype="int16")
        try:
            await asyncio.to_thread(stream.start)
        except Exception:
            stream.close()
            raise
        remainder = b""
        iterator = chunks.__aiter__()
        next_chunk = asyncio.create_task(iterator.__anext__())
        stop_waiter = asyncio.create_task(stop_event.wait())
        try:
            while True:
                done, _pending = await asyncio.wait(
                    {next_chunk, stop_waiter}, return_when=asyncio.FIRST_COMPLETED
                )
                if stop_waiter in done:
                    break
                try:
                    chunk = next_chunk.result()
                except StopAsyncIteration:
                    break
                data = remainder + chunk
                even_length = len(data) - len(data) % 2
                if even_length:
                    await asyncio.to_thread(stream.write, data[:even_length])
                remainder = data[even_length:]
                next_chunk = asyncio.create_task(iterator.__anext__())
        finally:
            for task in (next_chunk, stop_waiter):
                if not task.done():
                    task.cancel()
            await asyncio.gather(next_chunk, stop_waiter, return_exceptions=True)
            await asyncio.to_thread(stream.stop)
            stream.close()


class SpeechSynthesis:
    def __init__(
        self,
        settings: Settings,
        player: AudioPlayer | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.player = player or SoundDevicePlayer()
        self.client = client or httpx.AsyncClient(timeout=settings.request_timeout)
        self._owns_client = client is None

    async def speak(self, text: str, stop_event: asyncio.Event | None = None) -> None:
        if not text.strip():
            return
        stop = stop_event or asyncio.Event()
        provider = self.settings.tts_provider
        use_elevenlabs = bool(
            self.settings.elevenlabs_api_key and self.settings.elevenlabs_voice_id
        )
        if provider == "elevenlabs" or (provider == "auto" and use_elevenlabs):
            await self._speak_elevenlabs(text, stop)
            return
        if provider == "elevenlabs":
            raise VoiceDependencyError(
                "ElevenLabs TTS needs ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID in .env."
            )
        await asyncio.to_thread(self._speak_local, text, stop)

    async def _speak_elevenlabs(self, text: str, stop_event: asyncio.Event) -> None:
        secret = self.settings.elevenlabs_api_key
        voice_id = self.settings.elevenlabs_voice_id
        if not secret or not voice_id:
            raise VoiceDependencyError(
                "ElevenLabs TTS needs ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID in .env."
            )
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"
        try:
            async with self.client.stream(
                "POST",
                url,
                params={"output_format": "pcm_16000"},
                headers={
                    "xi-api-key": secret.get_secret_value(),
                    "accept": "application/octet-stream",
                },
                json={
                    "text": text,
                    "model_id": self.settings.elevenlabs_model_id,
                    "voice_settings": {
                        "stability": self.settings.elevenlabs_stability,
                        "similarity_boost": self.settings.elevenlabs_similarity_boost,
                    },
                },
            ) as response:
                response.raise_for_status()
                await self.player.play_stream(response.aiter_bytes(), stop_event)
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"ElevenLabs TTS failed ({exc.response.status_code}); check voice ID and quota."
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError("ElevenLabs TTS request failed. Check network connectivity.") from exc

    @staticmethod
    def _speak_local(text: str, stop_event: asyncio.Event) -> None:
        try:
            import pyttsx3
        except ImportError as exc:
            raise VoiceDependencyError(
                "No TTS is available. Set ElevenLabs credentials or install "
                "the local fallback with requirements-voice.txt."
            ) from exc
        engine = pyttsx3.init()

        def stop_if_interrupted(_name: str, _location: int, _length: int) -> None:
            if stop_event.is_set():
                engine.stop()

        engine.connect("started-word", stop_if_interrupted)
        try:
            engine.say(text)
            engine.runAndWait()
        finally:
            engine.stop()

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()
