"""Lazy microphone capture with WebRTC VAD and an energy fallback."""

import asyncio
import math
import struct
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any
import wave

from voice.errors import VoiceDependencyError


class VoiceActivityDetector:
    def __init__(self, mode: int = 2, energy_threshold: float = 350.0) -> None:
        self.energy_threshold = energy_threshold
        self._vad: Any | None = None
        try:
            import webrtcvad

            self._vad = webrtcvad.Vad(mode)
        except ImportError:
            pass

    def is_speech(self, frame: bytes, sample_rate: int = 16000) -> bool:
        if self._vad is not None:
            return self._vad.is_speech(frame, sample_rate)
        return self.rms(frame) >= self.energy_threshold

    @staticmethod
    def rms(frame: bytes) -> float:
        sample_count = len(frame) // 2
        if sample_count == 0:
            return 0.0
        samples = struct.unpack(f"<{sample_count}h", frame[: sample_count * 2])
        return math.sqrt(sum(sample * sample for sample in samples) / sample_count)


class AudioInput:
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: int = 30,
        silence_duration: float = 0.8,
        max_utterance_seconds: float = 20,
        min_speech_frames: int = 3,
        stream_factory: Callable[..., Any] | None = None,
        vad: VoiceActivityDetector | None = None,
    ) -> None:
        if frame_duration_ms not in {10, 20, 30}:
            raise ValueError("VAD frame duration must be 10, 20, or 30 milliseconds.")
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.silence_frames = max(1, round(silence_duration * 1000 / frame_duration_ms))
        self.max_frames = max(1, round(max_utterance_seconds * 1000 / frame_duration_ms))
        self.min_speech_frames = min_speech_frames
        self.stream_factory = stream_factory
        self.vad = vad or VoiceActivityDetector()

    async def capture_utterance(
        self,
        on_speech: Callable[[], None] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> bytes | None:
        loop = asyncio.get_running_loop()

        def notify_speech() -> None:
            if on_speech:
                loop.call_soon_threadsafe(on_speech)

        try:
            return await asyncio.to_thread(
                self._capture_blocking, notify_speech, cancel_event
            )
        except ImportError as exc:
            raise VoiceDependencyError(
                "Microphone support is optional. Install it with: "
                "python -m pip install -r requirements-voice.txt"
            ) from exc

    def _capture_blocking(
        self,
        on_speech: Callable[[], None],
        cancel_event: asyncio.Event | None,
    ) -> bytes | None:
        stream_factory = self.stream_factory
        if stream_factory is None:
            try:
                import sounddevice as sd
            except ImportError:
                raise
            stream_factory = sd.RawInputStream
        frame_samples = self.sample_rate * self.frame_duration_ms // 1000
        stream = stream_factory(
            samplerate=self.sample_rate,
            blocksize=frame_samples,
            channels=1,
            dtype="int16",
        )
        pre_roll: deque[bytes] = deque(maxlen=5)
        captured: list[bytes] = []
        speech_frames = 0
        silence_frames = 0
        with stream:
            for _ in range(self.max_frames):
                if cancel_event and cancel_event.is_set() and speech_frames == 0:
                    return None
                data, _overflowed = stream.read(frame_samples)
                frame = bytes(data)
                if self.vad.is_speech(frame, self.sample_rate):
                    if speech_frames == 0:
                        captured.extend(pre_roll)
                        on_speech()
                    captured.append(frame)
                    speech_frames += 1
                    silence_frames = 0
                elif speech_frames:
                    captured.append(frame)
                    silence_frames += 1
                    if silence_frames >= self.silence_frames:
                        break
                else:
                    pre_roll.append(frame)
            if speech_frames < self.min_speech_frames:
                return None
        return b"".join(captured)

    @staticmethod
    def save_wav(audio: bytes, filename: str | Path, sample_rate: int = 16000) -> str:
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio)
        return str(path)
