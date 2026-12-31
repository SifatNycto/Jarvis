"""Typed self-registering tools and provider-neutral function schemas."""

import inspect
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from core.events import AssistantEvent, EventBus
from core.llm.router import ToolCall
from memory.store import MemoryStore
from tools.safety import SafetyGate, SafetyLevel, ToolConfirmationRequired

logger = logging.getLogger(__name__)
ArgsModel = TypeVar("ArgsModel", bound=BaseModel)
ToolHandler = Callable[[BaseModel], Any | Awaitable[Any]]


class ToolError(RuntimeError):
    """Raised when tool lookup, validation, confirmation, or execution fails."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    safety: SafetyLevel
    handler: ToolHandler
    shell_command: bool = False

    def schema(self) -> dict[str, Any]:
        parameters = self.args_model.model_json_schema()
        parameters["additionalProperties"] = False
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        args_model: type[ArgsModel],
        safety: SafetyLevel,
        handler: Callable[[ArgsModel], Any | Awaitable[Any]],
        *,
        shell_command: bool = False,
    ) -> Tool:
        if not name.replace("_", "").isalnum() or not name:
            raise ValueError(f"Invalid tool name: {name}")
        if safety not in {"read_only", "reversible", "destructive"}:
            raise ValueError(f"Invalid safety classification: {safety}")
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        tool = Tool(name, description, args_model, safety, handler, shell_command)
        self._tools[name] = tool
        return tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolError(f"Unknown tool: {name}") from exc

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        safety_gate: SafetyGate,
        memory: MemoryStore | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self.registry = registry
        self.safety_gate = safety_gate
        self.memory = memory
        self.event_bus = event_bus

    async def execute(self, call: ToolCall) -> Any:
        tool = self.registry.get(call.name)
        unknown = set(call.arguments) - set(tool.args_model.model_fields)
        if unknown:
            raise ToolError(
                f"Unexpected arguments for {call.name}: {', '.join(sorted(unknown))}"
            )
        try:
            arguments = tool.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            raise ToolError(f"Invalid arguments for {call.name}: {exc}") from exc
        serialized_args = arguments.model_dump(mode="json")
        if tool.safety == "destructive" or tool.shell_command:
            try:
                approved = await self.safety_gate.confirm(
                    tool.name, tool.description, serialized_args
                )
            except ToolConfirmationRequired:
                if self.memory:
                    self.memory.add_audit_entry(tool.name, serialized_args, "denied")
                raise
            if not approved:
                if self.memory:
                    self.memory.add_audit_entry(tool.name, serialized_args, "denied")
                raise ToolConfirmationRequired(f"Execution of {tool.name} was not approved.")
        if self.event_bus:
            await self.event_bus.publish(
                AssistantEvent("tool_started", {"name": tool.name, "safety": tool.safety})
            )
        try:
            result = tool.handler(arguments)
            if inspect.isawaitable(result):
                result = await result
            if self.memory:
                self.memory.add_audit_entry(tool.name, serialized_args, "success")
            if self.event_bus:
                await self.event_bus.publish(
                    AssistantEvent("tool_finished", {"name": tool.name, "result": result})
                )
            return result
        except Exception as exc:
            if self.memory:
                self.memory.add_audit_entry(
                    tool.name, serialized_args, f"error:{type(exc).__name__}"
                )
            if self.event_bus:
                await self.event_bus.publish(
                    AssistantEvent("tool_failed", {"name": tool.name, "error": str(exc)})
                )
            logger.exception("Tool execution failed: %s", tool.name)
            raise

    async def execute_json(self, call: ToolCall) -> str:
        result = await self.execute(call)
        return json.dumps(result, default=str)
