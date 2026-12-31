from fastapi.testclient import TestClient

from config.settings import Settings
from core.events import AssistantEvent, EventBus
from memory.store import MemoryStore
from ui.app import ConfirmationManager, create_app


class FakeAssistant:
    def __init__(self, memory):
        self.memory = memory
        self.events = EventBus()
        self.prompts = []

    async def respond(self, text):
        self.prompts.append(text)
        await self.events.publish(
            AssistantEvent("transcript", {"role": "assistant", "text": "HUD reply"})
        )
        return "HUD reply"

    async def close(self):
        return None


def test_hud_serves_dashboard_state_images_and_confined_media(tmp_path):
    memory = MemoryStore(tmp_path / "data")
    assistant = FakeAssistant(memory)
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    (image_dir / "sample.png").write_bytes(b"png content")
    app = create_app(
        Settings(data_dir=tmp_path / "data", image_output_dir=image_dir),
        assistant=assistant,
        memory=memory,
    )

    with TestClient(app) as client:
        page = client.get("/")
        state = client.get("/api/state")
        images = client.get("/api/images")

        assert page.status_code == 200
        assert "Jarvis HUD" in page.text
        assert state.json()["state"] == "idle"
        assert images.json()[0]["name"] == "sample.png"
        assert client.get("/media/sample.png").content == b"png content"
        assert client.get("/media/../README.md").status_code == 404


def test_hud_websocket_dispatches_chat_to_assistant(tmp_path):
    memory = MemoryStore(tmp_path / "data")
    assistant = FakeAssistant(memory)
    app = create_app(
        Settings(data_dir=tmp_path / "data"),
        assistant=assistant,
        memory=memory,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            assert websocket.receive_json()["type"] == "snapshot"
            websocket.send_json({"type": "message", "text": "hello HUD"})
            for _ in range(5):
                packet = websocket.receive_json()
                if (
                    packet.get("type") == "event"
                    and packet["event"]["kind"] == "transcript"
                ):
                    break

    assert assistant.prompts == ["hello HUD"]


def test_confirmation_manager_awaits_explicit_hud_decision():
    import asyncio

    async def run():
        event_bus = EventBus()
        queue = event_bus.subscribe()
        manager = ConfirmationManager(event_bus)
        manager.connected_clients = 1
        pending = asyncio.create_task(manager.confirm("write_file", "Create a file", {"path": "x"}))
        request = await queue.get()
        request_id = request.payload["request_id"]

        assert manager.resolve(request_id, True)
        assert await pending
        assert not manager.resolve(request_id, False)

    asyncio.run(run())
