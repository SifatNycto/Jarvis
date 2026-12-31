"""Confirmation policy for operations that can change system state."""

import inspect
from collections.abc import Awaitable, Callable
from typing import Literal

SafetyLevel = Literal["read_only", "reversible", "destructive"]
ConfirmationCallback = Callable[[str, str, dict[str, object]], bool | Awaitable[bool]]


class ToolConfirmationRequired(PermissionError):
    """Raised when an operation requires approval that was not granted."""


class SafetyGate:
    def __init__(self, confirmation: ConfirmationCallback | None = None) -> None:
        self.confirmation = confirmation

    async def confirm(self, name: str, description: str, arguments: dict[str, object]) -> bool:
        if self.confirmation is None:
            raise ToolConfirmationRequired(
                f"Tool '{name}' requires explicit confirmation, but no confirmation handler is set."
            )
        answer = self.confirmation(name, description, arguments)
        if inspect.isawaitable(answer):
            answer = await answer
        return answer is True
