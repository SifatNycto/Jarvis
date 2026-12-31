"""Image generation adapters for OpenAI, Flux, and Gemini Imagen."""

import asyncio
import base64
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from config.settings import Settings
from tools.registry import ToolRegistry


class ImageGenerationError(RuntimeError):
    """Raised when image generation is unavailable or fails."""


@dataclass(frozen=True)
class ImageResult:
    path: str
    provider: str
    model: str
    prompt: str

    def as_dict(self) -> dict[str, str]:
        return {
            "path": self.path,
            "provider": self.provider,
            "model": self.model,
            "prompt": self.prompt,
        }


class ImageGenerator:
    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or httpx.AsyncClient(timeout=settings.request_timeout)
        self._owns_client = client is None

    async def generate(self, prompt: str) -> ImageResult:
        provider = self.settings.image_provider.casefold()
        if provider == "openai":
            image_bytes = await self._openai(prompt)
        elif provider == "gemini":
            image_bytes = await self._gemini(prompt)
        elif provider == "flux":
            image_bytes = await self._flux(prompt)
        else:
            raise ImageGenerationError(f"Unsupported image provider: {provider}")
        return self._save_image(image_bytes, provider, prompt)

    async def _openai(self, prompt: str) -> bytes:
        secret = self.settings.openai_image_api_key or self.settings.openai_api_key
        if not secret:
            raise ImageGenerationError(
                "Image generation needs OPENAI_IMAGE_API_KEY (or OPENAI_API_KEY) in .env."
            )
        try:
            response = await self.client.post(
                "https://api.openai.com/v1/images/generations",
                headers={"Authorization": f"Bearer {secret.get_secret_value()}"},
                json={
                    "model": self.settings.image_model,
                    "prompt": prompt,
                    "size": "1024x1024",
                },
            )
            response.raise_for_status()
            return base64.b64decode(response.json()["data"][0]["b64_json"], validate=True)
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise ImageGenerationError("OpenAI image generation failed.") from exc

    async def _gemini(self, prompt: str) -> bytes:
        secret = self.settings.gemini_api_key
        if not secret:
            raise ImageGenerationError("Imagen needs GEMINI_API_KEY in .env.")
        try:
            response = await self.client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{self.settings.image_model}:predict",
                headers={"x-goog-api-key": secret.get_secret_value()},
                json={"instances": [{"prompt": prompt}], "parameters": {"sampleCount": 1}},
            )
            response.raise_for_status()
            prediction = response.json()["predictions"][0]
            encoded = prediction.get("bytesBase64Encoded") or prediction.get("image", {}).get(
                "bytesBase64Encoded"
            )
            if not encoded:
                raise KeyError("No generated image bytes in response")
            return base64.b64decode(encoded, validate=True)
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise ImageGenerationError("Gemini Imagen generation failed.") from exc

    async def _flux(self, prompt: str) -> bytes:
        if not self.settings.flux_api_key:
            raise ImageGenerationError("Flux generation needs FLUX_API_KEY in .env.")
        token = self.settings.flux_api_key.get_secret_value()
        try:
            response = await self.client.post(
                "https://api.bfl.ai/v1/flux-pro-1.1",
                headers={"x-key": token, "accept": "application/json"},
                json={"prompt": prompt, "output_format": "jpeg"},
            )
            response.raise_for_status()
            polling_url = response.json()["polling_url"]
            if not polling_url.startswith("https://api.bfl.ai/"):
                raise ImageGenerationError("Flux provider returned an unsafe polling URL.")
            for _ in range(60):
                await asyncio.sleep(1)
                status_response = await self.client.get(
                    polling_url, headers={"x-key": token, "accept": "application/json"}
                )
                status_response.raise_for_status()
                result: dict[str, Any] = status_response.json()
                if result.get("status") == "Ready":
                    image_url = result.get("result", {}).get("sample")
                    if not image_url:
                        raise KeyError("Flux response did not contain an image URL")
                    if not image_url.startswith("https://"):
                        raise ImageGenerationError("Flux provider returned an unsafe image URL.")
                    image_response = await self.client.get(image_url)
                    image_response.raise_for_status()
                    return image_response.content
                if result.get("status") in {"Error", "Failed"}:
                    raise ImageGenerationError("Flux provider reported image generation failure.")
            raise ImageGenerationError("Flux image generation timed out.")
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise ImageGenerationError("Flux image generation failed.") from exc

    def _save_image(self, image_bytes: bytes, provider: str, prompt: str) -> ImageResult:
        if not image_bytes or len(image_bytes) > 25_000_000:
            raise ImageGenerationError("Image provider returned empty or oversized image data.")
        output_dir = self.settings.image_output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            extension = ".png"
        elif image_bytes.startswith(b"\xff\xd8\xff"):
            extension = ".jpg"
        else:
            raise ImageGenerationError("Image provider returned unrecognized image data.")
        filename = f"jarvis_{time.time_ns()}{extension}"
        path = (output_dir / filename).resolve()
        path.write_bytes(image_bytes)
        return ImageResult(str(path), provider, self.settings.image_model, prompt)

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()


class GenerateImageArgs(BaseModel):
    prompt: str = Field(min_length=3, max_length=2000)


def register_image_generation(registry: ToolRegistry, settings: Settings) -> None:
    async def generate(args: GenerateImageArgs) -> dict[str, str]:
        generator = ImageGenerator(settings)
        try:
            return (await generator.generate(args.prompt)).as_dict()
        finally:
            await generator.close()

    registry.register(
        "generate_image",
        "Generate an image from a prompt and save it under outputs/images.",
        GenerateImageArgs,
        "reversible",
        generate,
    )
