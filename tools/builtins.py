"""Registration of the built-in assistant tool set."""

from config.settings import Settings
from core.events import EventBus
from memory.store import MemoryStore
from tools.image_generation import register_image_generation
from tools.registry import ToolExecutor, ToolRegistry
from tools.reminders import register_reminder_tools
from tools.safety import ConfirmationCallback, SafetyGate
from tools.system import register_system_tools
from tools.vision import register_vision_tool
from tools.web_search import register_web_search


def build_tools(
    settings: Settings,
    memory: MemoryStore,
    event_bus: EventBus,
    confirmation: ConfirmationCallback | None = None,
) -> tuple[ToolRegistry, ToolExecutor]:
    registry = ToolRegistry()
    register_system_tools(registry, settings, allow_shell=True)
    register_reminder_tools(registry, memory)
    register_web_search(registry, settings)
    register_image_generation(registry, settings)
    register_vision_tool(registry, settings)
    _register_memory_tools(registry, memory)
    return registry, ToolExecutor(registry, SafetyGate(confirmation), memory, event_bus)


def _register_memory_tools(registry: ToolRegistry, memory: MemoryStore) -> None:
    from pydantic import BaseModel, Field

    class RememberArgs(BaseModel):
        key: str = Field(min_length=1, max_length=120)
        value: str = Field(min_length=1, max_length=2000)

    class RecallArgs(BaseModel):
        query: str = Field(default="", max_length=200)
        limit: int = Field(default=10, ge=1, le=50)

    def remember(args: RememberArgs) -> dict[str, str]:
        memory.set_fact(args.key, args.value)
        return {"key": args.key, "status": "saved"}

    registry.register(
        "remember_fact",
        "Save a user-provided preference or fact in long-term memory.",
        RememberArgs,
        "reversible",
        remember,
    )
    registry.register(
        "recall_memory",
        "Search saved long-term facts and preferences.",
        RecallArgs,
        "read_only",
        lambda args: memory.get_facts(args.query, args.limit),
    )
