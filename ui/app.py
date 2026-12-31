"""FastAPI and WebSocket interface for the local Jarvis HUD."""

import asyncio
import logging
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from config.settings import Settings
from core.events import AssistantEvent, EventBus
from core.orchestrator import Assistant
from memory.store import MemoryStore
from tools.builtins import build_tools
from tools.reminders import ReminderScheduler
from tools.safety import ToolConfirmationRequired

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


class ClientMessage(BaseModel):
    type: str
    text: str | None = Field(default=None, max_length=10000)
    request_id: str | None = None
    approved: bool | None = None


class DashboardState:
    def __init__(self) -> None:
        self.state = "idle"
        self.transcript: deque[dict[str, str]] = deque(maxlen=100)
        self.active_tools: dict[str, dict[str, Any]] = {}
        self.recent_reminders: deque[dict[str, Any]] = deque(maxlen=20)

    def apply(self, event: AssistantEvent) -> None:
        if event.kind == "state":
            self.state = str(event.payload.get("state", "idle"))
        elif event.kind == "transcript":
            self.transcript.append(
                {
                    "role": str(event.payload.get("role", "assistant")),
                    "text": str(event.payload.get("text", "")),
                }
            )
        elif event.kind == "tool_started":
            name = str(event.payload.get("name", "unknown"))
            self.active_tools[name] = dict(event.payload)
        elif event.kind in {"tool_finished", "tool_failed"}:
            self.active_tools.pop(str(event.payload.get("name", "")), None)
        elif event.kind == "reminder_due":
            self.recent_reminders.append(dict(event.payload))

    def snapshot(self, reminders: list[dict[str, Any]], images: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "state": self.state,
            "transcript": list(self.transcript),
            "active_tools": list(self.active_tools.values()),
            "reminders": reminders,
            "recent_reminders": list(self.recent_reminders),
            "images": images,
        }


class ConfirmationManager:
    def __init__(self, event_bus: EventBus) -> None:
        self.event_bus = event_bus
        self.pending: dict[str, asyncio.Future[bool]] = {}
        self.connected_clients = 0

    async def confirm(
        self, name: str, description: str, arguments: dict[str, object]
    ) -> bool:
        if self.connected_clients == 0:
            raise ToolConfirmationRequired(
                f"Tool '{name}' requires confirmation from an active HUD client."
            )
        request_id = str(uuid.uuid4())
        future = asyncio.get_running_loop().create_future()
        self.pending[request_id] = future
        await self.event_bus.publish(
            AssistantEvent(
                "confirmation_required",
                {
                    "request_id": request_id,
                    "name": name,
                    "description": description,
                    "arguments": arguments,
                },
            )
        )
        try:
            return await asyncio.wait_for(future, timeout=60)
        except TimeoutError:
            return False
        finally:
            self.pending.pop(request_id, None)

    def resolve(self, request_id: str, approved: bool) -> bool:
        future = self.pending.get(request_id)
        if future is None or future.done():
            return False
        future.set_result(approved)
        return True


def create_app(
    settings: Settings | None = None,
    assistant: Assistant | None = None,
    memory: MemoryStore | None = None,
) -> FastAPI:
    configured = settings or Settings()
    store = memory or (assistant.memory if assistant else MemoryStore(configured.data_dir))
    event_bus = assistant.events if assistant else EventBus()
    confirmations = ConfirmationManager(event_bus)
    if assistant is None:
        registry, executor = build_tools(
            configured, store, event_bus, confirmations.confirm
        )
        assistant = Assistant(
            configured,
            memory=store,
            event_bus=event_bus,
            tool_executor=executor,
            tool_schemas=registry.schemas(),
        )
    assistant_lock = asyncio.Lock()
    dashboard = DashboardState()
    event_queue: asyncio.Queue[AssistantEvent] | None = None
    event_task: asyncio.Task[None] | None = None
    reminder_task: asyncio.Task[None] | None = None
    reminder_stop: asyncio.Event | None = None
    response_tasks: set[asyncio.Task[None]] = set()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal event_queue, event_task, reminder_task, reminder_stop
        event_queue = event_bus.subscribe(maxsize=500)
        event_task = asyncio.create_task(_update_dashboard(event_queue, dashboard))
        reminder_stop = asyncio.Event()
        reminder_task = asyncio.create_task(
            ReminderScheduler(store, event_bus).run(reminder_stop)
        )
        try:
            yield
        finally:
            reminder_stop.set()
            for task in (event_task, reminder_task):
                if task:
                    task.cancel()
            for task in response_tasks:
                task.cancel()
            await asyncio.gather(
                *(task for task in (event_task, reminder_task) if task),
                *response_tasks,
                return_exceptions=True,
            )
            if event_queue:
                event_bus.unsubscribe(event_queue)
            await assistant.close()

    app = FastAPI(title="Jarvis HUD", lifespan=lifespan)
    app.state.dashboard = dashboard
    app.state.confirmations = confirmations
    app.state.events = event_bus
    app.state.memory = store
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return dashboard.snapshot(store.list_reminders(), _list_images(configured.image_output_dir))

    @app.get("/api/reminders")
    async def get_reminders() -> list[dict[str, Any]]:
        return store.list_reminders(include_completed=True)

    @app.get("/api/images")
    async def get_images() -> list[dict[str, Any]]:
        return _list_images(configured.image_output_dir)

    @app.get("/media/{filename}")
    async def get_image(filename: str) -> FileResponse:
        if Path(filename).name != filename:
            from fastapi import HTTPException

            raise HTTPException(status_code=404, detail="Image not found.")
        image_dir = configured.image_output_dir.expanduser().resolve()
        image_path = (image_dir / filename).resolve()
        try:
            image_path.relative_to(image_dir)
        except ValueError:
            from fastapi import HTTPException

            raise HTTPException(status_code=404, detail="Image not found.")
        if not image_path.is_file():
            from fastapi import HTTPException

            raise HTTPException(status_code=404, detail="Image not found.")
        return FileResponse(image_path)

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        confirmations.connected_clients += 1
        client_queue = event_bus.subscribe(maxsize=200)
        sender = asyncio.create_task(
            _send_events(
                websocket,
                client_queue,
                store,
                configured.image_output_dir,
            )
        )
        try:
            await websocket.send_json(
                {
                    "type": "snapshot",
                    "data": dashboard.snapshot(
                        store.list_reminders(), _list_images(configured.image_output_dir)
                    ),
                }
            )
            while True:
                try:
                    message = ClientMessage.model_validate(await websocket.receive_json())
                except ValidationError as exc:
                    await websocket.send_json(
                        {"type": "error", "message": f"Invalid message: {exc.errors()[0]['msg']}"}
                    )
                    continue
                if message.type == "message" and message.text and message.text.strip():
                    response_task = asyncio.create_task(
                        _respond(assistant, assistant_lock, event_bus, message.text.strip())
                    )
                    response_tasks.add(response_task)
                    response_task.add_done_callback(response_tasks.discard)
                elif (
                    message.type == "confirmation"
                    and message.request_id
                    and message.approved is not None
                ):
                    confirmations.resolve(message.request_id, message.approved)
                else:
                    await websocket.send_json(
                        {"type": "error", "message": "Unsupported or incomplete message."}
                    )
        except WebSocketDisconnect:
            pass
        finally:
            confirmations.connected_clients -= 1
            event_bus.unsubscribe(client_queue)
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    return app


async def _update_dashboard(
    queue: asyncio.Queue[AssistantEvent], dashboard: DashboardState
) -> None:
    while True:
        dashboard.apply(await queue.get())


async def _send_events(
    websocket: WebSocket,
    queue: asyncio.Queue[AssistantEvent],
    memory: MemoryStore,
    image_dir: Path,
) -> None:
    while True:
        event = await queue.get()
        await websocket.send_json(
            {
                "type": "event",
                "event": {
                    **asdict(event),
                    "created_at": event.created_at.isoformat(),
                },
            }
        )
        if event.kind == "tool_finished" and event.payload.get("name") == "generate_image":
            await websocket.send_json(
                {
                    "type": "images",
                    "images": _list_images(image_dir),
                }
            )
        if event.kind == "tool_finished" and event.payload.get("name") in {
            "create_reminder",
            "complete_reminder",
            "delete_reminder",
        }:
            await websocket.send_json(
                {"type": "reminders", "reminders": memory.list_reminders()}
            )


async def _respond(
    assistant: Assistant,
    lock: asyncio.Lock,
    event_bus: EventBus,
    text: str,
) -> None:
    async with lock:
        try:
            await assistant.respond(text)
        except Exception as exc:
            logger.exception("HUD prompt failed")
            await event_bus.publish(AssistantEvent("ui_error", {"message": str(exc)}))


def _list_images(image_dir: Path) -> list[dict[str, Any]]:
    root = image_dir.expanduser().resolve()
    if not root.is_dir():
        return []
    image_paths = [
        path
        for path in root.iterdir()
        if not path.is_symlink()
        and path.is_file()
        and path.suffix.casefold() in {".png", ".jpg", ".jpeg", ".webp"}
    ]
    return [
        {
            "name": path.name,
            "url": f"/media/{path.name}",
            "modified_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
            "size": path.stat().st_size,
        }
        for path in sorted(image_paths, key=lambda item: item.stat().st_mtime, reverse=True)
    ][:50]
