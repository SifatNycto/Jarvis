"""Reminder CRUD tools and an async due-reminder notifier."""

import asyncio
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from core.events import AssistantEvent, EventBus
from memory.store import MemoryStore
from tools.registry import ToolRegistry


class CreateReminderArgs(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    due_at: datetime


class ReminderIdArgs(BaseModel):
    reminder_id: int = Field(gt=0)


class ListRemindersArgs(BaseModel):
    include_completed: bool = False


class ReminderTools:
    def __init__(self, memory: MemoryStore) -> None:
        self.memory = memory

    def register(self, registry: ToolRegistry) -> None:
        registry.register(
            "create_reminder", "Create a reminder at an ISO-8601 date and time.",
            CreateReminderArgs, "reversible", self.create
        )
        registry.register(
            "list_reminders", "List active reminders, optionally including completed reminders.",
            ListRemindersArgs, "read_only", self.list
        )
        registry.register(
            "complete_reminder", "Mark a reminder as completed.",
            ReminderIdArgs, "reversible", self.complete
        )
        registry.register(
            "delete_reminder", "Permanently delete a reminder.",
            ReminderIdArgs, "destructive", self.delete
        )

    def create(self, args: CreateReminderArgs) -> dict[str, Any]:
        if args.due_at.tzinfo is None:
            raise ValueError("Reminder due_at must include a timezone.")
        reminder_id = self.memory.add_reminder(args.text, args.due_at)
        return {"id": reminder_id, "text": args.text, "due_at": args.due_at.isoformat()}

    def list(self, args: ListRemindersArgs) -> list[dict[str, Any]]:
        return self.memory.list_reminders(args.include_completed)

    def complete(self, args: ReminderIdArgs) -> dict[str, Any]:
        return {"id": args.reminder_id, "completed": self.memory.complete_reminder(args.reminder_id)}

    def delete(self, args: ReminderIdArgs) -> dict[str, Any]:
        return {"id": args.reminder_id, "deleted": self.memory.delete_reminder(args.reminder_id)}


class ReminderScheduler:
    def __init__(
        self,
        memory: MemoryStore,
        event_bus: EventBus,
        interval_seconds: float = 1.0,
    ) -> None:
        self.memory = memory
        self.event_bus = event_bus
        self.interval_seconds = interval_seconds

    async def run(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            for reminder in self.memory.due_reminders():
                await self.event_bus.publish(AssistantEvent("reminder_due", reminder))
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.interval_seconds)
            except TimeoutError:
                continue


def register_reminder_tools(registry: ToolRegistry, memory: MemoryStore) -> None:
    ReminderTools(memory).register(registry)
