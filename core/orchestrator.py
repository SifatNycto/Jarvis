"""Shared asynchronous assistant loop for text and voice clients."""

import json
import logging
import uuid
from collections.abc import Sequence
from typing import Any

from config.settings import Settings
from core.events import AssistantEvent, EventBus
from core.llm.router import LLMClient, LLMRouter
from memory.store import MemoryStore
from tools.registry import ToolExecutor
from tools.safety import ToolConfirmationRequired

logger = logging.getLogger(__name__)
SYSTEM_PROMPT = (
    "You are Jarvis, a helpful personal assistant. Be accurate, concise, and clear. "
    "Do not claim to have performed actions you did not perform."
)


class Assistant:
    def __init__(
        self,
        settings: Settings,
        memory: MemoryStore | None = None,
        router: LLMClient | None = None,
        event_bus: EventBus | None = None,
        session_id: str | None = None,
        tool_executor: ToolExecutor | None = None,
        tool_schemas: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.settings = settings
        self.memory = memory or MemoryStore(settings.data_dir, settings.max_history_messages)
        self.router = router or LLMRouter(settings)
        self.events = event_bus or EventBus()
        self.session_id = session_id or str(uuid.uuid4())
        self.tool_executor = tool_executor
        self.tool_schemas = tuple(tool_schemas)

    async def respond(self, user_text: str) -> str:
        text = user_text.strip()
        if not text:
            raise ValueError("Message cannot be empty.")
        await self.events.publish(AssistantEvent("transcript", {"role": "user", "text": text}))
        self.memory.add_message(self.session_id, "user", text)
        await self.events.publish(AssistantEvent("state", {"state": "thinking"}))
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self.memory.recent_messages(self.session_id),
        ]
        try:
            for _ in range(5):
                stream_method = getattr(self.router, "stream", None)
                if stream_method:
                    async def publish_delta(delta: str) -> None:
                        await self.events.publish(
                            AssistantEvent("assistant_delta", {"text": delta})
                        )

                    response = await stream_method(
                        messages, self.tool_schemas, on_delta=publish_delta
                    )
                else:
                    response = await self.router.complete(messages, self.tool_schemas)
                if not response.tool_calls:
                    break
                if self.tool_executor is None:
                    raise RuntimeError("Model requested tools, but no tool executor is configured.")
                await self.events.publish(AssistantEvent("state", {"state": "executing_tool"}))
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.text,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": json.dumps(call.arguments),
                                },
                            }
                            for call in response.tool_calls
                        ],
                    }
                )
                for call in response.tool_calls:
                    try:
                        result = await self.tool_executor.execute_json(call)
                    except ToolConfirmationRequired as exc:
                        result = json.dumps({"error": str(exc)})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": result,
                        }
                    )
            else:
                raise RuntimeError("Tool execution limit reached without a final model response.")
        except Exception:
            await self.events.publish(AssistantEvent("state", {"state": "error"}))
            logger.exception("Assistant response failed")
            raise
        answer = response.text.strip()
        if not answer:
            answer = "I didn't receive a text response. Check your model provider configuration."
        self.memory.add_message(self.session_id, "assistant", answer)
        await self.events.publish(AssistantEvent("transcript", {"role": "assistant", "text": answer}))
        await self.events.publish(AssistantEvent("state", {"state": "idle"}))
        return answer

    async def close(self) -> None:
        await self.router.close()
