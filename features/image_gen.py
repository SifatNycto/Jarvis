import asyncio
import logging

from config.settings import get_settings
from tools.image_generation import ImageGenerationError, ImageGenerator


logger = logging.getLogger(__name__)


def generate_image(prompt: str) -> str | None:
    async def generate_and_close() -> str:
        generator = ImageGenerator(get_settings())
        try:
            return (await generator.generate(prompt)).path
        finally:
            await generator.close()

    try:
        return asyncio.run(generate_and_close())
    except ImageGenerationError as exc:
        logger.error("%s", exc)
        return None