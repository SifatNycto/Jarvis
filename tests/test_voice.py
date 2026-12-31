import asyncio
import json
import sys
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from config.settings import Settings
from core.events import EventBus
from voice.audio import AudioInput, VoiceActivityDetector
from voice.errors import VoiceDependencyError
from voice.runtime import VoicePipeline
from voice.stt import SpeechToText
from voice.tts import SoundDevicePlayer, SpeechSynthesis
from voice.wake_word import WakeWord


def test_energy_vad_and_wake_word_without_audio_dependencies():
    speech_frame = b"\xff\x7f" * 480
    silence_frame = b"\x00\x00" * 480
    detector = VoiceActivityDetector(energy_threshold=200)

    assert detector.is_speech(speech_frame)
    assert not detector.is_speech(silence_frame)
    assert WakeWord("Hey Jarvis").extract_command("hey JARVIS, what's next?") == "what's next?"
    assert WakeWord("Jarvis").extract_command("hello there") is None


@pytest.mark.asyncio
async def test_audio_capture_uses_vad_and_calls_speech_callback():
    speech_frame = b"\x01\x00" * 480
    silence_frame = b"\x00\x00" * 480

    class FakeStream:
        def __init__(self, **_kwargs):
            self.frames = iter([speech_frame, speech_frame, silence_frame, silence_frame])

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, _samples):
            return next(self.frames), False

    class FakeVAD:
        def is_speech(self, frame, _sample_rate):
            return frame == speech_frame

    speech_detected = asyncio.Event()
    audio = AudioInput(
        silence_duration=0.06,
        min_speech_frames=2,
        stream_factory=FakeStream,
        vad=FakeVAD(),
    )

    captured = await audio.capture_utterance(on_speech=speech_detected.set)

    assert captured == speech_frame * 2 + silence_frame * 2
    assert speech_detected.is_set()


@pytest.mark.asyncio
async def test_cloud_stt_uses_mocked_upload_and_returns_transcript():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-stt-key"
        assert b"name=\"file\"" in request.content
        return httpx.Response(200, json={"text": "spoken words"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    stt = SpeechToText(
        Settings(
            stt_provider="openai",
            stt_api_key=SecretStr("test-stt-key"),
        ),
        client,
    )

    assert await stt.transcribe_bytes(b"\x00\x00" * 160) == "spoken words"
    await stt.close()


@pytest.mark.asyncio
async def test_elevenlabs_stream_passes_voice_settings_and_audio_chunks():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.headers["xi-api-key"] == "test-tts-key"
        assert payload["voice_settings"] == {"stability": 0.4, "similarity_boost": 0.8}
        assert request.url.params["output_format"] == "pcm_16000"
        return httpx.Response(200, content=b"\x01\x00\x02\x00")

    class FakePlayer:
        def __init__(self):
            self.audio = bytearray()

        async def play_stream(self, chunks, stop_event):
            async for chunk in chunks:
                if stop_event.is_set():
                    break
                self.audio.extend(chunk)

    player = FakePlayer()
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    tts = SpeechSynthesis(
        Settings(
            tts_provider="elevenlabs",
            elevenlabs_api_key=SecretStr("test-tts-key"),
            elevenlabs_voice_id="voice-id",
            elevenlabs_stability=0.4,
            elevenlabs_similarity_boost=0.8,
        ),
        player=player,
        client=client,
    )

    await tts.speak("hello")
    await tts.close()

    assert player.audio == b"\x01\x00\x02\x00"


@pytest.mark.asyncio
async def test_sounddevice_player_stops_stream_when_barge_in_event_is_set(monkeypatch):
    class FakeStream:
        def __init__(self, **_kwargs):
            self.written = []
            self.stopped = False

        def start(self):
            return None

        def write(self, data):
            self.written.append(data)

        def stop(self):
            self.stopped = True

        def close(self):
            return None

    stream = FakeStream()
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(RawOutputStream=lambda **_kwargs: stream),
    )

    async def endless_chunks():
        yield b"\x01\x00"
        await asyncio.Event().wait()

    interrupted = asyncio.Event()
    playback = asyncio.create_task(SoundDevicePlayer().play_stream(endless_chunks(), interrupted))
    await asyncio.sleep(0.02)
    interrupted.set()
    await asyncio.wait_for(playback, timeout=1)

    assert stream.written == [b"\x01\x00"]
    assert stream.stopped


@pytest.mark.asyncio
async def test_voice_pipeline_barge_in_stops_speech_and_transcribes_followup():
    class FakeAudio:
        def __init__(self):
            self.calls = 0

        async def capture_utterance(self, on_speech=None, cancel_event=None):
            self.calls += 1
            if self.calls == 1:
                return b"first"
            if self.calls == 2:
                on_speech()
                return b"barge"
            raise RuntimeError("end test")

    class FakeSTT:
        async def transcribe_bytes(self, audio):
            return "Hey Jarvis first command" if audio == b"first" else "Hey Jarvis follow up"

        async def close(self):
            return None

    class FakeTTS:
        def __init__(self):
            self.interruptions = []

        async def speak(self, _text, stop_event):
            await asyncio.sleep(0)
            self.interruptions.append(stop_event.is_set())

        async def close(self):
            return None

    class FakeAssistant:
        def __init__(self):
            self.events = EventBus()
            self.commands = []

        async def respond(self, command):
            self.commands.append(command)
            return "answer"

    assistant = FakeAssistant()
    tts = FakeTTS()
    pipeline = VoicePipeline(
        assistant,
        FakeAudio(),
        FakeSTT(),
        tts,
        WakeWord("Hey Jarvis"),
    )

    with pytest.raises(RuntimeError, match="end test"):
        await pipeline.run()

    assert assistant.commands == ["first command", "follow up"]
    assert tts.interruptions[0]


@pytest.mark.asyncio
async def test_missing_local_tts_dependency_is_actionable(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def missing_pyttsx3(name, *args, **kwargs):
        if name == "pyttsx3":
            raise ImportError("mock missing optional package")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_pyttsx3)
    tts = SpeechSynthesis(Settings(tts_provider="local"))

    with pytest.raises(VoiceDependencyError, match="requirements-voice.txt"):
        await tts.speak("hello")
    await tts.close()
