"""Backward-compatible synchronous interface to the modular LLM router."""

import asyncio
import logging

from config.settings import get_settings
from core.llm.router import LLMError, LLMRouter

logger = logging.getLogger(__name__)


def ask_llm(prompt: str) -> str | None:
    """Ask the selected model using the historical blocking API."""
    async def ask() -> str:
        router = LLMRouter(get_settings())
        try:
            return (await router.complete([{"role": "user", "content": prompt}])).text
        finally:
            await router.close()

    try:
        return asyncio.run(ask())
    except LLMError as exc:
        logger.error("LLM error: %s", exc)
        return None