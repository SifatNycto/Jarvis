"""Optional image analysis using OpenAI's vision-capable chat endpoint."""

import base64

import httpx
from pydantic import BaseModel, Field

from config.settings import Settings
from tools.registry import ToolRegistry
from tools.system import resolve_allowed_path


class AnalyzeImageArgs(BaseModel):
    path: str = Field(min_length=1, max_length=1024)
    question: str = Field(default="Describe this image.", max_length=500)


async def analyze_image(settings: Settings, path: str, question: str) -> str:
    secret = settings.openai_api_key or settings.openai_image_api_key
    if not secret:
        raise RuntimeError("Image analysis needs OPENAI_API_KEY in .env.")
    image_path = resolve_allowed_path(settings.allowed_dir, path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image does not exist: {path}")
    if image_path.stat().st_size > 20_000_000:
        raise ValueError("Image exceeds the 20 MB analysis limit.")
    suffix = image_path.suffix.casefold()
    media_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(suffix)
    if not media_type:
        raise ValueError("Image analysis supports JPEG, PNG, and WebP files.")
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    async with httpx.AsyncClient(timeout=settings.request_timeout) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {secret.get_secret_value()}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{media_type};base64,{encoded}"
                                },
                            },
                        ],
                    }
                ],
            },
        )
        response.raise_for_status()
        try:
            return response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Vision provider returned an unexpected response.") from exc


def register_vision_tool(registry: ToolRegistry, settings: Settings) -> None:
    async def handler(args: AnalyzeImageArgs) -> dict[str, str]:
        return {"analysis": await analyze_image(settings, args.path, args.question)}

    registry.register(
        "analyze_image",
        "Analyze an image under the configured allowed directory.",
        AnalyzeImageArgs,
        "read_only",
        handler,
    )
