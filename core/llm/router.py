"""Async language model routing for OpenAI, Gemini, Anthropic, and Ollama."""

import asyncio
import inspect
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from config.settings import Settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when a configured model provider cannot complete a request."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: tuple[ToolCall, ...] = ()


DeltaCallback = Callable[[str], Any]


class LLMClient(Protocol):
    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
    ) -> LLMResponse: ...

    async def stream(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
        on_delta: DeltaCallback | None = None,
    ) -> LLMResponse: ...

    async def close(self) -> None: ...


class LLMRouter:
    """Routes requests to a configured provider using its native HTTP API."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._client = client

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
    ) -> LLMResponse:
        if self.settings.llm_provider in ("ollama", "openai"):
            return await self._openai_compatible(messages, tools)
        if self.settings.llm_provider == "gemini":
            return await self._gemini(messages, tools)
        if self.settings.llm_provider == "anthropic":
            return await self._anthropic(messages, tools)
        raise LLMError(f"Unsupported LLM provider: {self.settings.llm_provider}")

    async def stream(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
        on_delta: DeltaCallback | None = None,
    ) -> LLMResponse:
        """Stream text deltas while returning any structured tool calls."""
        if self.settings.llm_provider in ("ollama", "openai"):
            return await self._openai_compatible(messages, tools, on_delta=on_delta)
        if self.settings.llm_provider == "gemini":
            return await self._gemini(messages, tools, on_delta=on_delta)
        if self.settings.llm_provider == "anthropic":
            return await self._anthropic(messages, tools, on_delta=on_delta)
        raise LLMError(f"Unsupported LLM provider: {self.settings.llm_provider}")

    async def _openai_compatible(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        on_delta: DeltaCallback | None = None,
    ) -> LLMResponse:
        base_url = (
            self.settings.llm_base_url.rstrip("/")
            if self.settings.llm_provider == "ollama"
            else "https://api.openai.com"
        )
        headers: dict[str, str] = {}
        api_key = self.settings.provider_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        elif self.settings.llm_provider == "openai":
            raise LLMError("OpenAI API key is missing. Set OPENAI_API_KEY in .env.")
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": list(messages),
            "stream": on_delta is not None,
        }
        if tools:
            payload["tools"] = list(tools)
        try:
            if on_delta:
                async with self._get_client().stream(
                    "POST", f"{base_url}/v1/chat/completions", json=payload, headers=headers
                ) as response:
                    response.raise_for_status()
                    return await self._consume_openai_stream(response, on_delta)
            response = await self._request(
                "POST", f"{base_url}/v1/chat/completions", json=payload, headers=headers
            )
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMError(self._provider_error(exc)) from exc
        try:
            choice = response.json()["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM provider returned an unexpected response.") from exc
        return self._openai_message(choice)

    async def _consume_openai_stream(
        self, response: httpx.Response, on_delta: DeltaCallback
    ) -> LLMResponse:
        text_parts: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                delta = json.loads(data)["choices"][0]["delta"]
            except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
                raise LLMError("LLM stream contained malformed data.") from exc
            content = delta.get("content")
            if content:
                text_parts.append(content)
                await self._emit(on_delta, content)
            for item in delta.get("tool_calls", []):
                index = item.get("index", 0)
                call = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                call["id"] += item.get("id", "")
                function = item.get("function", {})
                call["name"] += function.get("name", "")
                call["arguments"] += function.get("arguments", "")
        tool_calls = tuple(
            ToolCall(
                id=call["id"],
                name=call["name"],
                arguments=self._parse_arguments(call["arguments"]),
            )
            for _, call in sorted(calls.items())
        )
        return LLMResponse("".join(text_parts), tool_calls)

    async def _gemini(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        on_delta: DeltaCallback | None = None,
    ) -> LLMResponse:
        api_key = self.settings.provider_api_key()
        if not api_key:
            raise LLMError("Gemini API key is missing. Set GEMINI_API_KEY in .env.")
        contents: list[dict[str, Any]] = []
        for item in messages:
            role = item["role"]
            if role == "system":
                continue
            if role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": item["name"],
                                    "response": {"result": item.get("content", "")},
                                }
                            }
                        ],
                    }
                )
                continue
            parts: list[dict[str, Any]] = []
            if item.get("content"):
                parts.append({"text": str(item["content"])})
            for call in item.get("tool_calls", []):
                function = call["function"]
                parts.append(
                    {
                        "functionCall": {
                            "name": function["name"],
                            "args": self._parse_arguments(function.get("arguments", "{}")),
                        }
                    }
                )
            contents.append({"role": "model" if role == "assistant" else "user", "parts": parts})
        payload: dict[str, Any] = {"contents": contents}
        system = next((str(item["content"]) for item in messages if item["role"] == "system"), None)
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        declarations = [self._to_gemini_function(item) for item in tools]
        if declarations:
            payload["tools"] = [{"functionDeclarations": declarations}]
        endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.llm_model}:"
        )
        headers = {"x-goog-api-key": api_key}
        if on_delta:
            try:
                async with self._get_client().stream(
                    "POST",
                    f"{endpoint}streamGenerateContent?alt=sse",
                    json=payload,
                    headers=headers,
                ) as response:
                    response.raise_for_status()
                    return await self._consume_gemini_stream(response, on_delta)
            except httpx.HTTPError as exc:
                raise LLMError("Gemini streaming request failed.") from exc
        response = await self._request(
            "POST", f"{endpoint}generateContent", json=payload, headers=headers
        )
        try:
            parts = response.json()["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Gemini returned an unexpected response.") from exc
        text = "".join(part.get("text", "") for part in parts)
        calls = tuple(
            ToolCall(
                id=f"gemini-{index}",
                name=part["functionCall"]["name"],
                arguments=part["functionCall"].get("args", {}),
            )
            for index, part in enumerate(parts)
            if "functionCall" in part
        )
        return LLMResponse(text, calls)

    async def _consume_gemini_stream(
        self, response: httpx.Response, on_delta: DeltaCallback
    ) -> LLMResponse:
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            try:
                parts = json.loads(line[5:].strip())["candidates"][0]["content"]["parts"]
            except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
                raise LLMError("Gemini stream contained malformed data.") from exc
            for part in parts:
                if part.get("text"):
                    text_parts.append(part["text"])
                    await self._emit(on_delta, part["text"])
                if "functionCall" in part:
                    function = part["functionCall"]
                    calls.append(
                        ToolCall(
                            id=f"gemini-{len(calls)}",
                            name=function["name"],
                            arguments=function.get("args", {}),
                        )
                    )
        return LLMResponse("".join(text_parts), tuple(calls))

    async def _anthropic(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        on_delta: DeltaCallback | None = None,
    ) -> LLMResponse:
        api_key = self.settings.provider_api_key()
        if not api_key:
            raise LLMError("Anthropic API key is missing. Set ANTHROPIC_API_KEY in .env.")
        anthropic_messages: list[dict[str, Any]] = []
        for item in messages:
            role = item["role"]
            if role == "system":
                continue
            if role == "tool":
                anthropic_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": item["tool_call_id"],
                                "content": item.get("content", ""),
                            }
                        ],
                    }
                )
                continue
            if role == "assistant" and item.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if item.get("content"):
                    blocks.append({"type": "text", "text": item["content"]})
                for call in item["tool_calls"]:
                    function = call["function"]
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call["id"],
                            "name": function["name"],
                            "input": self._parse_arguments(function.get("arguments", "{}")),
                        }
                    )
                anthropic_messages.append({"role": "assistant", "content": blocks})
            else:
                anthropic_messages.append(
                    {"role": role, "content": str(item.get("content", ""))}
                )
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "max_tokens": 2048,
            "messages": anthropic_messages,
        }
        system = next((str(item["content"]) for item in messages if item["role"] == "system"), None)
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [self._to_anthropic_tool(item) for item in tools]
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
        if on_delta:
            payload["stream"] = True
            try:
                async with self._get_client().stream(
                    "POST", "https://api.anthropic.com/v1/messages",
                    json=payload, headers=headers
                ) as response:
                    response.raise_for_status()
                    return await self._consume_anthropic_stream(response, on_delta)
            except httpx.HTTPError as exc:
                raise LLMError("Anthropic streaming request failed.") from exc
        response = await self._request(
            "POST", "https://api.anthropic.com/v1/messages", json=payload, headers=headers
        )
        try:
            blocks = response.json()["content"]
        except (KeyError, TypeError) as exc:
            raise LLMError("Anthropic returned an unexpected response.") from exc
        text = "".join(block.get("text", "") for block in blocks if block.get("type") == "text")
        calls = tuple(
            ToolCall(
                id=block["id"],
                name=block["name"],
                arguments=block.get("input", {}),
            )
            for block in blocks
            if block.get("type") == "tool_use"
        )
        return LLMResponse(text, calls)

    async def _consume_anthropic_stream(
        self, response: httpx.Response, on_delta: DeltaCallback
    ) -> LLMResponse:
        text_parts: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        current_event = ""
        async for line in response.aiter_lines():
            if line.startswith("event:"):
                current_event = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            try:
                data = json.loads(line[5:].strip())
            except json.JSONDecodeError as exc:
                raise LLMError("Anthropic stream contained malformed data.") from exc
            if current_event == "content_block_start":
                block = data.get("content_block", {})
                if block.get("type") == "tool_use":
                    calls[data["index"]] = {
                        "id": block["id"],
                        "name": block["name"],
                        "arguments": "",
                    }
            elif current_event == "content_block_delta":
                delta = data.get("delta", {})
                if delta.get("type") == "text_delta":
                    text = delta.get("text", "")
                    text_parts.append(text)
                    await self._emit(on_delta, text)
                elif delta.get("type") == "input_json_delta":
                    calls.setdefault(data["index"], {"id": "", "name": "", "arguments": ""})
                    calls[data["index"]]["arguments"] += delta.get("partial_json", "")
        tool_calls = tuple(
            ToolCall(
                id=call["id"],
                name=call["name"],
                arguments=self._parse_arguments(call["arguments"] or "{}"),
            )
            for _, call in sorted(calls.items())
        )
        return LLMResponse("".join(text_parts), tool_calls)

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        last_error: httpx.HTTPError | None = None
        for attempt in range(self.settings.max_retries + 1):
            try:
                response = await self._get_client().request(method, url, **kwargs)
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500 and exc.response.status_code != 429:
                    raise LLMError(self._provider_error(exc)) from exc
                last_error = exc
            except httpx.HTTPError as exc:
                last_error = exc
            if attempt < self.settings.max_retries:
                await asyncio.sleep(0.25 * (2**attempt))
        assert last_error is not None
        raise LLMError(self._provider_error(last_error)) from last_error

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.settings.request_timeout)
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @staticmethod
    async def _emit(callback: DeltaCallback, text: str) -> None:
        result = callback(text)
        if inspect.isawaitable(result):
            await result

    @staticmethod
    def _openai_message(message: dict[str, Any]) -> LLMResponse:
        calls = tuple(
            ToolCall(
                id=item["id"],
                name=item["function"]["name"],
                arguments=LLMRouter._parse_arguments(item["function"].get("arguments", "{}")),
            )
            for item in message.get("tool_calls", [])
        )
        return LLMResponse(message.get("content") or "", calls)

    @staticmethod
    def _parse_arguments(value: str | dict[str, Any]) -> dict[str, Any]:
        try:
            parsed = json.loads(value) if isinstance(value, str) else value
        except json.JSONDecodeError as exc:
            raise LLMError("LLM returned invalid tool-call JSON.") from exc
        if not isinstance(parsed, dict):
            raise LLMError("LLM tool-call arguments must be a JSON object.")
        return parsed

    @staticmethod
    def _to_gemini_function(tool: dict[str, Any]) -> dict[str, Any]:
        function = tool.get("function", tool)
        return {
            "name": function["name"],
            "description": function.get("description", ""),
            "parameters": function.get("parameters", {"type": "object", "properties": {}}),
        }

    @staticmethod
    def _to_anthropic_tool(tool: dict[str, Any]) -> dict[str, Any]:
        function = tool.get("function", tool)
        return {
            "name": function["name"],
            "description": function.get("description", ""),
            "input_schema": function.get(
                "parameters", {"type": "object", "properties": {}}
            ),
        }

    def _provider_error(self, exc: Exception) -> str:
        if isinstance(exc, httpx.ConnectError) and self.settings.llm_provider == "ollama":
            return (
                "Cannot connect to Ollama. Start Ollama and ensure the configured model "
                f"'{self.settings.llm_model}' is installed."
            )
        if isinstance(exc, httpx.HTTPStatusError):
            return f"{self.settings.llm_provider} request failed ({exc.response.status_code})."
        logger.warning("LLM request failed: %s", type(exc).__name__)
        return f"{self.settings.llm_provider} request failed due to a network or server error."
