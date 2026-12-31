import json

import httpx
import pytest
from pydantic import SecretStr

from config.settings import Settings
from core.events import AssistantEvent, EventBus
from core.llm.router import LLMResponse, LLMRouter
from core.orchestrator import Assistant
from memory.store import MemoryStore


def test_settings_reads_unprefixed_provider_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-token")

    settings = Settings(llm_provider="openai")

    assert settings.provider_api_key() == "test-token"
    assert settings.openai_api_key == SecretStr("test-token")


def test_empty_api_keys_are_treated_as_missing():
    settings = Settings(
        llm_provider="openai",
        openai_api_key="",
        openai_image_api_key="   ",
    )

    assert settings.provider_api_key() is None
    assert settings.openai_image_api_key is None


def test_memory_keeps_only_recent_sliding_window(tmp_path):
    memory = MemoryStore(tmp_path, max_history_messages=2)
    for role, text in [("user", "one"), ("assistant", "two"), ("user", "three")]:
        memory.add_message("session", role, text)

    assert memory.recent_messages("session") == [
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
    ]


def test_memory_persists_structured_facts(tmp_path):
    first = MemoryStore(tmp_path)
    first.set_fact("preferred_name", "Ada")

    assert MemoryStore(tmp_path).get_facts("Ada") == [
        {"key": "preferred_name", "value": "Ada"}
    ]


@pytest.mark.asyncio
async def test_router_parses_structured_tool_call_with_mocked_provider():
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://ollama.test/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "function": {
                                        "name": "remember",
                                        "arguments": json.dumps({"key": "name"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LLMRouter(
        Settings(llm_base_url="http://ollama.test"),
        client=client,
    )
    result = await router.complete(
        [{"role": "user", "content": "remember my name"}],
        [{"type": "function", "function": {"name": "remember"}}],
    )
    await router.close()

    assert result.tool_calls[0].name == "remember"
    assert result.tool_calls[0].arguments == {"key": "name"}


@pytest.mark.asyncio
async def test_gemini_stream_emits_text_deltas():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith(":streamGenerateContent")
        assert request.headers["x-goog-api-key"] == "gemini-test"
        stream = (
            'data: {"candidates":[{"content":{"parts":[{"text":"hello"}]}}]}\n\n'
            'data: {"candidates":[{"content":{"parts":[{"text":" there"}]}}]}\n\n'
        )
        return httpx.Response(200, content=stream.encode())

    router = LLMRouter(
        Settings(
            llm_provider="gemini",
            llm_model="gemini-test-model",
            gemini_api_key=SecretStr("gemini-test"),
        ),
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    chunks = []
    result = await router.stream([{"role": "user", "content": "say hello"}], on_delta=chunks.append)
    await router.close()

    assert result.text == "hello there"
    assert chunks == ["hello", " there"]


@pytest.mark.asyncio
async def test_anthropic_stream_emits_text_and_assembles_tool_call():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        events = [
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}}),
            ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "tool-1", "name": "remember", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"key\":\"name\"}"}}),
        ]
        body = "".join(
            f"event: {event}\ndata: {json.dumps(payload)}\n\n"
            for event, payload in events
        )
        return httpx.Response(200, content=body.encode())

    router = LLMRouter(
        Settings(
            llm_provider="anthropic",
            llm_model="claude-test",
            anthropic_api_key=SecretStr("anthropic-test"),
        ),
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    chunks = []
    result = await router.stream([{"role": "user", "content": "remember"}], on_delta=chunks.append)
    await router.close()

    assert result.text == "done"
    assert chunks == ["done"]
    assert result.tool_calls[0].arguments == {"key": "name"}


@pytest.mark.asyncio
async def test_orchestrator_persists_text_and_publishes_states(tmp_path):
    class FakeRouter:
        async def complete(self, messages, tools=()):
            from core.llm.router import LLMResponse

            assert messages[-1]["content"] == "hello"
            return LLMResponse("hi there")

        async def close(self):
            return None

    settings = Settings(data_dir=tmp_path)
    memory = MemoryStore(tmp_path)
    bus = EventBus()
    queue = bus.subscribe()
    assistant = Assistant(settings, memory, FakeRouter(), bus, session_id="test")

    assert await assistant.respond("hello") == "hi there"
    events = [queue.get_nowait() for _ in range(queue.qsize())]

    assert [event.payload.get("state") for event in events if event.kind == "state"] == [
        "thinking",
        "idle",
    ]
    assert memory.recent_messages("test") == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]


@pytest.mark.asyncio
async def test_orchestrator_streams_deltas_to_event_bus(tmp_path):
    class StreamingRouter:
        async def complete(self, messages, tools=()):
            raise AssertionError("stream path should be used")

        async def stream(self, messages, tools=(), on_delta=None):
            await on_delta("hello ")
            await on_delta("there")
            return LLMResponse("hello there")

        async def close(self):
            return None

    bus = EventBus()
    queue = bus.subscribe()
    assistant = Assistant(
        Settings(data_dir=tmp_path),
        router=StreamingRouter(),
        event_bus=bus,
        session_id="stream-test",
    )

    assert await assistant.respond("hello") == "hello there"
    events = [queue.get_nowait() for _ in range(queue.qsize())]
    deltas = [event.payload["text"] for event in events if event.kind == "assistant_delta"]

    assert deltas == ["hello ", "there"]
