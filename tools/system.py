"""Safe system and file tools with strict allowed-root confinement."""

import os
import platform
import shutil
import subprocess
import webbrowser
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from config.settings import Settings
from tools.registry import ToolRegistry


class EmptyArgs(BaseModel):
    pass


class URLArgs(BaseModel):
    url: str = Field(min_length=8, max_length=2048)


class OpenAppArgs(BaseModel):
    app: Literal["calculator", "file_manager", "text_editor"]


class VolumeArgs(BaseModel):
    volume: int = Field(ge=0, le=100)


class FileSearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    limit: int = Field(default=30, ge=1, le=100)


class FilePathArgs(BaseModel):
    path: str = Field(min_length=1, max_length=1024)


class WriteFileArgs(FilePathArgs):
    content: str = Field(max_length=1_000_000)


class ShellArgs(BaseModel):
    command: str = Field(min_length=1, max_length=1000)


def resolve_allowed_path(root: Path, raw_path: str) -> Path:
    allowed_root = root.expanduser().resolve()
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = allowed_root / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(allowed_root)
    except ValueError as exc:
        raise PermissionError("Path must stay inside the configured allowed directory.") from exc
    return resolved


def register_system_tools(
    registry: ToolRegistry, settings: Settings, *, allow_shell: bool = False
) -> None:
    root = settings.allowed_dir

    def system_stats(_: EmptyArgs) -> dict[str, str]:
        disk = shutil.disk_usage(root.expanduser().resolve())
        return {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor() or "unknown",
            "cpu_count": str(os.cpu_count() or 0),
            "free_disk_bytes": str(disk.free),
        }

    def open_app(args: OpenAppArgs) -> dict[str, str]:
        if os.name == "nt":
            commands = {
                "calculator": ["calc.exe"],
                "file_manager": ["explorer.exe"],
                "text_editor": ["notepad.exe"],
            }
        elif sys_platform_is_macos():
            commands = {
                "calculator": ["open", "-a", "Calculator"],
                "file_manager": ["open", str(Path.home())],
                "text_editor": ["open", "-a", "TextEdit"],
            }
        else:
            commands = {
                "calculator": [shutil.which("gnome-calculator") or ""],
                "file_manager": [shutil.which("xdg-open") or "", str(Path.home())],
                "text_editor": [
                    shutil.which("gedit") or shutil.which("mousepad") or "",
                ],
            }
        command = commands[args.app]
        if not command[0]:
            raise RuntimeError(f"No supported {args.app.replace('_', ' ')} application was found.")
        subprocess.Popen(command, cwd=root.expanduser().resolve())
        return {"app": args.app, "status": "started"}

    def open_url(args: URLArgs) -> dict[str, Any]:
        parsed = urlparse(args.url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Only valid http:// and https:// URLs can be opened.")
        opened = webbrowser.open(args.url)
        return {"opened": opened, "url": args.url}

    def search_files(args: FileSearchArgs) -> list[str]:
        base = root.expanduser().resolve()
        matches: list[str] = []
        query = args.query.casefold()
        for path in base.rglob("*"):
            if len(matches) >= args.limit:
                break
            if path.is_file() and query in path.name.casefold():
                matches.append(str(path.relative_to(base)))
        return matches

    def read_file(args: FilePathArgs) -> dict[str, str]:
        path = resolve_allowed_path(root, args.path)
        if not path.is_file():
            raise FileNotFoundError(f"File does not exist: {args.path}")
        if path.stat().st_size > 1_000_000:
            raise ValueError("File exceeds the 1 MB read limit.")
        return {"path": str(path), "content": path.read_text(encoding="utf-8")}

    def write_file(args: WriteFileArgs) -> dict[str, str]:
        path = resolve_allowed_path(root, args.path)
        if path.exists():
            raise FileExistsError("Refusing to overwrite an existing file.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.content, encoding="utf-8")
        return {"path": str(path), "status": "created"}

    def media_info(_: EmptyArgs) -> dict[str, Any]:
        try:
            import sounddevice
        except ImportError as exc:
            raise RuntimeError(
                "Audio device information needs optional voice packages: "
                "install requirements-voice.txt."
            ) from exc
        devices = sounddevice.query_devices()
        return {
            "devices": [
                {
                    "name": device["name"],
                    "inputs": int(device["max_input_channels"]),
                    "outputs": int(device["max_output_channels"]),
                }
                for device in devices
            ]
        }

    def get_volume(_: EmptyArgs) -> dict[str, Any]:
        if sys_platform_is_macos():
            result = subprocess.run(
                ["osascript", "-e", "output volume of (get volume settings)"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            return {"volume": int(result.stdout.strip())}
        if shutil.which("amixer"):
            result = subprocess.run(
                ["amixer", "get", "Master"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            return {"details": result.stdout[-2000:]}
        if os.name == "nt":
            endpoint = windows_volume_endpoint()
            return {"volume": round(endpoint.GetMasterVolumeLevelScalar() * 100)}
        raise RuntimeError("Volume inspection is unsupported on this host.")

    def set_volume(args: VolumeArgs) -> dict[str, Any]:
        if sys_platform_is_macos():
            subprocess.run(
                ["osascript", "-e", f"set volume output volume {args.volume}"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            return {"volume": args.volume}
        if shutil.which("amixer"):
            subprocess.run(
                ["amixer", "sset", "Master", f"{args.volume}%"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            return {"volume": args.volume}
        if os.name == "nt":
            endpoint = windows_volume_endpoint()
            endpoint.SetMasterVolumeLevelScalar(args.volume / 100, None)
            return {"volume": args.volume}
        raise RuntimeError(
            "Volume control is unsupported on this host. Install the platform audio controls."
        )

    registry.register(
        "system_stats", "Read basic host and Python runtime information.", EmptyArgs,
        "read_only", system_stats
    )
    registry.register(
        "open_url", "Open a validated HTTP or HTTPS URL in the default browser.", URLArgs,
        "reversible", open_url
    )
    registry.register(
        "open_app", "Open one of the allowlisted desktop applications.",
        OpenAppArgs, "reversible", open_app
    )
    registry.register(
        "search_files", "Search file names under the configured allowed directory.",
        FileSearchArgs, "read_only", search_files
    )
    registry.register(
        "read_file", "Read a UTF-8 text file under the configured allowed directory.",
        FilePathArgs, "read_only", read_file
    )
    registry.register(
        "write_file", "Create a new UTF-8 text file under the allowed directory.",
        WriteFileArgs, "destructive", write_file
    )
    registry.register(
        "media_info", "List available audio input/output devices.",
        EmptyArgs, "read_only", media_info
    )
    registry.register(
        "get_volume", "Read system output volume when supported.", EmptyArgs,
        "read_only", get_volume
    )
    registry.register(
        "set_volume", "Set system output volume from 0 to 100 percent.", VolumeArgs,
        "reversible", set_volume
    )
    if allow_shell and settings.shell_enabled:
        def run_shell(args: ShellArgs) -> dict[str, Any]:
            completed = subprocess.run(
                args.command,
                shell=True,
                cwd=root.expanduser().resolve(),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            return {
                "return_code": completed.returncode,
                "stdout": completed.stdout[-4000:],
                "stderr": completed.stderr[-4000:],
            }

        registry.register(
            "run_shell", "Run an arbitrary shell command in the allowed directory.",
            ShellArgs, "destructive", run_shell, shell_command=True
        )


def windows_volume_endpoint():
    try:
        from comtypes import CLSCTX_ALL
        from ctypes import POINTER, cast
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    except ImportError as exc:
        raise RuntimeError(
            "Windows volume control needs pycaw: install requirements-system.txt."
        ) from exc
    device = AudioUtilities.GetSpeakers()
    interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return cast(interface, POINTER(IAudioEndpointVolume))


def sys_platform_is_macos() -> bool:
    return platform.system() == "Darwin"
