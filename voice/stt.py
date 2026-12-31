"""Local faster-whisper and cloud OpenAI-compatible speech recognition."""

import asyncio
import tempfile
import wave
from pathlib import Path
from threading import Lock

import httpx

from config.settings import Settings
from voice.errors import VoiceDependencyError

_model_lock = Lock()
_models: dict[str, object] = {}


class SpeechToText:
    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or httpx.AsyncClient(timeout=settings.request_timeout)
        self._owns_client = client is None

    async def transcribe_bytes(self, audio: bytes, sample_rate: int = 16000) -> str | None:
        if not audio:
            return None
        if self.settings.stt_provider == "openai":
            return await self._cloud_transcribe(audio, sample_rate)
        return await asyncio.to_thread(self._local_transcribe, audio, sample_rate)

    async def transcribe_file(self, audio_path: str | Path) -> str | None:
        path = Path(audio_path)
        if self.settings.stt_provider == "openai":
            return await self._cloud_file_transcribe(path)
        try:
            return await asyncio.to_thread(self._local_file_transcribe, path)
        except ImportError as exc:
            raise self._local_dependency_error() from exc

    def _local_transcribe(self, audio: bytes, sample_rate: int) -> str | None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
            path = Path(audio_file.name)
        try:
            with wave.open(str(path), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio)
            return self._local_file_transcribe(path)
        finally:
            path.unlink(missing_ok=True)

    def _local_file_transcribe(self, path: Path) -> str | None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise self._local_dependency_error() from exc
        with _model_lock:
            model = _models.get(self.settings.stt_model)
            if model is None:
                model = WhisperModel(self.settings.stt_model, compute_type="int8")
                _models[self.settings.stt_model] = model
        segments, _info = model.transcribe(str(path), beam_size=5)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return text or None

    async def _cloud_transcribe(self, audio: bytes, sample_rate: int) -> str | None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
            path = Path(audio_file.name)
        try:
            with wave.open(str(path), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio)
            return await self._cloud_file_transcribe(path)
        finally:
            path.unlink(missing_ok=True)

    async def _cloud_file_transcribe(self, path: Path) -> str | None:
        secret = self.settings.stt_api_key or self.settings.openai_api_key
        if not secret:
            raise VoiceDependencyError(
                "Cloud STT needs STT_API_KEY or OPENAI_API_KEY in .env."
            )
        try:
            with path.open("rb") as audio_file:
                response = await self.client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {secret.get_secret_value()}"},
                    data={"model": "gpt-4o-mini-transcribe"},
                    files={"file": (path.name, audio_file, "audio/wav")},
                )
            response.raise_for_status()
            return response.json().get("text", "").strip() or None
        except (httpx.HTTPError, ValueError) as exc:
            raise RuntimeError("Cloud speech recognition failed.") from exc

    @staticmethod
    def _local_dependency_error() -> VoiceDependencyError:
        return VoiceDependencyError(
            "Local speech recognition needs faster-whisper. "
            "Install it with: python -m pip install -r requirements-voice.txt"
        )

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()
