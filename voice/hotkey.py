"""Optional global hotkey for interrupting speech playback."""

from collections.abc import Callable
from typing import Any


class InterruptHotkey:
    def __init__(
        self,
        callback: Callable[[], None],
        hotkey: str = "<ctrl>+<shift>+space",
    ) -> None:
        self.callback = callback
        self.hotkey = hotkey
        self._listener: Any | None = None

    def start(self) -> bool:
        try:
            from pynput.keyboard import GlobalHotKeys
        except ImportError:
            return False
        self._listener = GlobalHotKeys({self.hotkey: self.callback})
        self._listener.start()
        return True

    def stop(self) -> None:
        if self._listener:
            self._listener.stop()
            self._listener = None
