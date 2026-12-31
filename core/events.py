"""In-process asynchronous event distribution."""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


AssistantState = Literal[
    "idle", "listening", "thinking", "executing_tool", "speaking", "error"
]


@dataclass(frozen=True)
class AssistantEvent:
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class EventBus:
    """Fan out events to independent asynchronous subscribers."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[AssistantEvent]] = set()

    def subscribe(self, maxsize: int = 100) -> asyncio.Queue[AssistantEvent]:
        queue: asyncio.Queue[AssistantEvent] = asyncio.Queue(maxsize=maxsize)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[AssistantEvent]) -> None:
        self._subscribers.discard(queue)

    async def publish(self, event: AssistantEvent) -> None:
        for queue in tuple(self._subscribers):
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(event)
