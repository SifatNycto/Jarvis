"""Jarvis command-line entry point."""

import argparse
import asyncio
import logging
from collections.abc import Sequence
from typing import Any

from config.settings import Settings
from core.events import EventBus
from core.llm.router import LLMError, LLMResponse
from core.orchestrator import Assistant
from memory.store import MemoryStore
from tools.builtins import build_tools
from tools.reminders import ReminderScheduler
from voice.audio import AudioInput
from voice.errors import VoiceDependencyError
from voice.hotkey import InterruptHotkey
from voice.runtime import VoicePipeline
from voice.stt import SpeechToText
from voice.tts import SpeechSynthesis
from voice.wake_word import WakeWord


class DryRunRouter:
    """Deterministic local responder used for smoke tests without credentials."""

    async def complete(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]] = ()
    ) -> LLMResponse:
        prompt = next(
            (item["content"] for item in reversed(messages) if item["role"] == "user"), ""
        )
        return LLMResponse(f"Dry run response: {prompt}")

    async def close(self) -> None:
        return None


async def run_text(settings: Settings, prompt: str | None, dry_run: bool) -> int:
    router = DryRunRouter() if dry_run else None
    memory = MemoryStore(settings.data_dir, settings.max_history_messages)
    events = EventBus()
    reminder_queue = events.subscribe()
    reminder_stop = asyncio.Event()
    reminder_task = asyncio.create_task(ReminderScheduler(memory, events).run(reminder_stop))
    notification_task = asyncio.create_task(_print_reminders(reminder_queue))

    registry, executor = build_tools(settings, memory, events, _confirm_action)
    assistant = Assistant(
        settings,
        memory=memory,
        router=router,
        event_bus=events,
        tool_executor=executor,
        tool_schemas=registry.schemas(),
    )
    try:
        if prompt is not None:
            print(await assistant.respond(prompt))
            return 0
        print("Jarvis text mode. Type /quit to exit.")
        while True:
            try:
                text = await asyncio.to_thread(input, "You: ")
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if text.strip().lower() in {"/quit", "/exit"}:
                return 0
            if not text.strip():
                continue
            print(f"Jarvis: {await assistant.respond(text)}")
    except (LLMError, OSError, ValueError) as exc:
        logging.error("%s", exc)
        return 1
    except Exception:
        logging.exception("Assistant operation failed")
        return 1
    finally:
        reminder_stop.set()
        notification_task.cancel()
        await asyncio.gather(reminder_task, notification_task, return_exceptions=True)
        await assistant.close()


async def _print_reminders(queue: asyncio.Queue) -> None:
    while True:
        event = await queue.get()
        if event.kind == "reminder_due":
            print(f"\nReminder: {event.payload['text']}")


async def _confirm_action(
    name: str, description: str, arguments: dict[str, object]
) -> bool:
    serialized = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
    question = f"Allow destructive action '{name}' ({description}) [{serialized}]? Type yes: "
    answer = await asyncio.to_thread(input, question)
    return answer.strip().casefold() == "yes"


async def run_voice(settings: Settings) -> int:
    memory = MemoryStore(settings.data_dir, settings.max_history_messages)
    events = EventBus()
    reminder_queue = events.subscribe()
    reminder_stop = asyncio.Event()
    reminder_task = asyncio.create_task(ReminderScheduler(memory, events).run(reminder_stop))
    notification_task = asyncio.create_task(_print_reminders(reminder_queue))
    registry, executor = build_tools(settings, memory, events, _confirm_action)
    assistant = Assistant(
        settings,
        memory=memory,
        event_bus=events,
        tool_executor=executor,
        tool_schemas=registry.schemas(),
    )
    pipeline = VoicePipeline(
        assistant,
        AudioInput(),
        SpeechToText(settings),
        SpeechSynthesis(settings),
        WakeWord(settings.wake_word),
        InterruptHotkey(lambda: pipeline.interrupt(), settings.interrupt_hotkey),
    )
    try:
        await pipeline.run()
    except (VoiceDependencyError, LLMError, OSError, RuntimeError) as exc:
        logging.error("%s", exc)
        return 1
    finally:
        reminder_stop.set()
        notification_task.cancel()
        await asyncio.gather(reminder_task, notification_task, return_exceptions=True)
        await assistant.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Modular AI personal assistant")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--text", action="store_true", help="Run interactive text mode")
    modes.add_argument("--voice", action="store_true", help="Run voice mode (optional dependencies)")
    modes.add_argument("--web", action="store_true", help="Run the local FastAPI WebSocket HUD")
    parser.add_argument("--prompt", help="Send one text prompt and exit")
    parser.add_argument("--dry-run", action="store_true", help="Use a local deterministic responder")
    args = parser.parse_args()
    if args.prompt and not args.text:
        parser.error("--prompt requires --text")
    if args.voice:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        return asyncio.run(run_voice(Settings()))
    if args.web:
        return run_hud(Settings())
    return asyncio.run(run_text(Settings(), args.prompt, args.dry_run))


def run_hud(settings: Settings) -> int:
    try:
        import uvicorn
    except ImportError:
        logging.error(
            "The local HUD is optional. Install it with: "
            "python -m pip install -r requirements-hud.txt"
        )
        return 1
    from ui.app import create_app

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())