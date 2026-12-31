import asyncio
import base64
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from pydantic import BaseModel, Field, SecretStr

from config.settings import Settings
from core.events import EventBus
from core.llm.router import LLMResponse, ToolCall
from core.orchestrator import Assistant
from memory.store import MemoryStore
from tools.image_generation import ImageGenerationError, ImageGenerator
from tools.registry import ToolError, ToolExecutor, ToolRegistry
from tools.reminders import ReminderScheduler, register_reminder_tools
from tools.safety import SafetyGate, ToolConfirmationRequired
from tools.system import resolve_allowed_path


class EchoArgs(BaseModel):
    value: str = Field(min_length=1)


@pytest.mark.asyncio
async def test_registry_generates_schema_and_executes_typed_tool(tmp_path):
    registry = ToolRegistry()
    registry.register("echo", "Echo a value", EchoArgs, "read_only", lambda args: args.value)
    memory = MemoryStore(tmp_path)
    executor = ToolExecutor(registry, SafetyGate(), memory)

    assert registry.schemas()[0]["function"]["parameters"]["properties"]["value"]["type"] == "string"
    assert await executor.execute(ToolCall("1", "echo", {"value": "hello"})) == "hello"
    assert memory.path.exists()
    with pytest.raises(ToolError, match="Invalid arguments"):
        await executor.execute(ToolCall("2", "echo", {"value": ""}))
    with pytest.raises(ToolError, match="Unexpected arguments"):
        await executor.execute(ToolCall("3", "echo", {"value": "ok", "extra": True}))


@pytest.mark.asyncio
async def test_destructive_tool_requires_explicit_positive_confirmation(tmp_path):
    registry = ToolRegistry()
    calls: list[str] = []
    registry.register(
        "delete_item", "Delete item", EchoArgs, "destructive",
        lambda args: calls.append(args.value) or "deleted",
    )
    memory = MemoryStore(tmp_path)
    executor = ToolExecutor(registry, SafetyGate(lambda *_: False), memory)

    with pytest.raises(ToolConfirmationRequired):
        await executor.execute(ToolCall("1", "delete_item", {"value": "x"}))
    assert calls == []
    with memory._connect() as connection:
        assert connection.execute("SELECT outcome FROM tool_audit").fetchone()["outcome"] == "denied"


@pytest.mark.asyncio
async def test_reversible_tool_does_not_prompt_and_shell_always_does():
    registry = ToolRegistry()
    registry.register("update", "Update item", EchoArgs, "reversible", lambda args: args.value)
    registry.register(
        "script", "Run script", EchoArgs, "reversible", lambda args: args.value,
        shell_command=True,
    )
    executor = ToolExecutor(registry, SafetyGate())

    assert await executor.execute(ToolCall("1", "update", {"value": "ok"})) == "ok"
    with pytest.raises(ToolConfirmationRequired, match="explicit confirmation"):
        await executor.execute(ToolCall("2", "script", {"value": "danger"}))


def test_path_confinement_rejects_parent_escape_and_resolves_valid_path(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "note.txt").write_text("ok", encoding="utf-8")

    assert resolve_allowed_path(allowed, "note.txt") == (allowed / "note.txt").resolve()
    with pytest.raises(PermissionError, match="inside"):
        resolve_allowed_path(allowed, "../outside.txt")


def test_path_confinement_rejects_symlink_escape(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = allowed / "link.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is not permitted in this environment.")

    with pytest.raises(PermissionError):
        resolve_allowed_path(allowed, "link.txt")


@pytest.mark.asyncio
async def test_reminder_crud_and_scheduler_notifies_due_items_once(tmp_path):
    memory = MemoryStore(tmp_path)
    registry = ToolRegistry()
    register_reminder_tools(registry, memory)
    executor = ToolExecutor(
        registry, SafetyGate(lambda *_: True), memory
    )
    due = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    created = json.loads(
        await executor.execute_json(
            ToolCall("1", "create_reminder", {"text": "test", "due_at": due})
        )
    )
    assert created["id"] > 0
    assert len(memory.list_reminders()) == 1

    bus = EventBus()
    queue = bus.subscribe()
    scheduler = ReminderScheduler(memory, bus, interval_seconds=0.01)
    stop = asyncio.Event()
    task = asyncio.create_task(scheduler.run(stop))
    event = await asyncio.wait_for(queue.get(), timeout=1)
    stop.set()
    await task
    assert event.kind == "reminder_due"
    assert memory.due_reminders() == []
    assert memory.complete_reminder(created["id"])
    assert memory.list_reminders() == []
    assert memory.delete_reminder(created["id"])


@pytest.mark.asyncio
async def test_orchestrator_dispatches_tool_and_returns_followup_response(tmp_path):
    class FakeRouter:
        def __init__(self):
            self.turn = 0

        async def complete(self, messages, tools=()):
            self.turn += 1
            if self.turn == 1:
                assert tools[0]["function"]["name"] == "echo"
                return LLMResponse(
                    "",
                    (ToolCall("call-1", "echo", {"value": "from model"}),),
                )
            assert messages[-1]["role"] == "tool"
            assert json.loads(messages[-1]["content"]) == "from model"
            return LLMResponse("tool complete")

        async def close(self):
            return None

    registry = ToolRegistry()
    registry.register("echo", "Echo", EchoArgs, "read_only", lambda args: args.value)
    memory = MemoryStore(tmp_path)
    executor = ToolExecutor(registry, SafetyGate(), memory)
    assistant = Assistant(
        Settings(data_dir=tmp_path),
        memory=memory,
        router=FakeRouter(),
        tool_executor=executor,
        tool_schemas=registry.schemas(),
    )

    assert await assistant.respond("run echo") == "tool complete"


@pytest.mark.asyncio
async def test_openai_image_adapter_saves_mocked_png_and_metadata(tmp_path):
    png = b"\x89PNG\r\n\x1a\nmock-image"

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "test-image-model"
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(png).decode()}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    generator = ImageGenerator(
        Settings(
            openai_image_api_key=SecretStr("test"),
            image_model="test-image-model",
            image_output_dir=tmp_path / "images",
        ),
        client,
    )
    result = await generator.generate("blue geometric flower")
    await generator.close()

    assert result.provider == "openai"
    assert result.path.endswith(".png")
    from pathlib import Path

    assert Path(result.path).read_bytes() == png


@pytest.mark.asyncio
async def test_image_adapter_reports_missing_credentials(tmp_path):
    generator = ImageGenerator(Settings(image_output_dir=tmp_path))
    with pytest.raises(ImageGenerationError, match="OPENAI_IMAGE_API_KEY"):
        await generator.generate("a blue flower")
    await generator.close()
