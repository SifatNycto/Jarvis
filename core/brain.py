"""Backward-compatible synchronous interface to the modular LLM router."""

import asyncio
import logging

from config.settings import get_settings
from core.llm.router import LLMError, LLMRouter

logger = logging.getLogger(__name__)


def ask_llm(prompt: str) -> str | None:
    """Ask the selected model using the historical blocking API."""
    try:
        return asyncio.run(LLMRouter(get_settings()).complete([{"role": "user", "content": prompt}])).text
    except LLMError as exc:
        logger.error("LLM error: %s", exc)
        return None