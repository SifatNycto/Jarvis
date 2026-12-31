"""Shared asynchronous assistant loop for text and voice clients."""

import logging
import uuid
from collections.abc import Sequence

from config.settings import Settings
from core.events import AssistantEvent, EventBus
from core.llm.router import LLMClient, LLMRouter
from memory.store import MemoryStore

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
    ) -> None:
        self.settings = settings
        self.memory = memory or MemoryStore(settings.data_dir, settings.max_history_messages)
        self.router = router or LLMRouter(settings)
        self.events = event_bus or EventBus()
        self.session_id = session_id or str(uuid.uuid4())

    async def respond(self, user_text: str) -> str:
        text = user_text.strip()
        if not text:
            raise ValueError("Message cannot be empty.")
        await self.events.publish(AssistantEvent("transcript", {"role": "user", "text": text}))
        self.memory.add_message(self.session_id, "user", text)
        await self.events.publish(AssistantEvent("state", {"state": "thinking"}))
        messages: Sequence[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self.memory.recent_messages(self.session_id),
        ]
        try:
            response = await self.router.complete(messages)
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
