"""Web search providers returning compact snippets for LLM summarization."""

from typing import Any

import httpx
from pydantic import BaseModel, Field

from config.settings import Settings
from tools.registry import ToolRegistry


class WebSearchError(RuntimeError):
    """Raised when a search request fails or the provider is unavailable."""


class WebSearch:
    def __init__(
        self, settings: Settings, client: httpx.AsyncClient | None = None
    ) -> None:
        self.settings = settings
        self.client = client or httpx.AsyncClient(timeout=settings.request_timeout)
        self._owns_client = client is None

    async def search(self, query: str, limit: int = 5) -> list[dict[str, str]]:
        if self.settings.tavily_api_key:
            return await self._tavily(query, limit)
        return await self._duckduckgo(query, limit)

    async def _tavily(self, query: str, limit: int) -> list[dict[str, str]]:
        key = self.settings.tavily_api_key
        if key is None:
            raise WebSearchError("Tavily API key is missing.")
        try:
            response = await self.client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": key.get_secret_value(),
                    "query": query,
                    "max_results": limit,
                    "include_answer": False,
                },
            )
            response.raise_for_status()
            results = response.json().get("results", [])
            return [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("content", ""),
                }
                for item in results[:limit]
            ]
        except (httpx.HTTPError, ValueError) as exc:
            raise WebSearchError("Web search request failed. Check TAVILY_API_KEY and connectivity.") from exc

    async def _duckduckgo(self, query: str, limit: int) -> list[dict[str, str]]:
        try:
            response = await self.client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            )
            response.raise_for_status()
            data: dict[str, Any] = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise WebSearchError("Free DuckDuckGo search failed. Check network connectivity.") from exc
        results: list[dict[str, str]] = []
        if data.get("AbstractText"):
            results.append(
                {
                    "title": data.get("Heading", ""),
                    "url": data.get("AbstractURL", ""),
                    "snippet": data["AbstractText"],
                }
            )
        for item in data.get("RelatedTopics", []):
            if "Text" in item and "FirstURL" in item:
                results.append(
                    {"title": item["Text"], "url": item["FirstURL"], "snippet": item["Text"]}
                )
            for nested in item.get("Topics", []):
                if "Text" in nested and "FirstURL" in nested:
                    results.append(
                        {
                            "title": nested["Text"],
                            "url": nested["FirstURL"],
                            "snippet": nested["Text"],
                        }
                    )
        return results[:limit]

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()


def register_web_search(registry: ToolRegistry, settings: Settings) -> None:
    class SearchArgs(BaseModel):
        query: str = Field(min_length=2, max_length=500)
        limit: int = Field(default=5, ge=1, le=10)

    async def search(args: SearchArgs) -> list[dict[str, str]]:
        searcher = WebSearch(settings)
        try:
            return await searcher.search(args.query, args.limit)
        finally:
            await searcher.close()

    registry.register(
        "web_search",
        "Search the web and return source links and snippets to summarize.",
        SearchArgs,
        "read_only",
        search,
    )
