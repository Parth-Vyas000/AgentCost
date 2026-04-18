"""
Search tool with free-tier-first strategy.

Primary: DuckDuckGo (no API key)
Fallback: Tavily (if key provided)
"""

from __future__ import annotations

import time
from typing import Any


def search_web(
    query: str,
    max_results: int = 5,
    timeout_seconds: int = 10,
    primary: str = "duckduckgo",
    fallback: str = "tavily",
) -> list[dict[str, Any]]:
    """Return normalized search results: title, url, snippet, source."""
    query = (query or "").strip()
    if not query:
        return []

    if primary == "duckduckgo":
        results = _search_duckduckgo(query=query, max_results=max_results)
        if results:
            return results
        if fallback == "tavily":
            return _search_tavily(query=query, max_results=max_results, timeout_seconds=timeout_seconds)
        return []

    if primary == "tavily":
        results = _search_tavily(query=query, max_results=max_results, timeout_seconds=timeout_seconds)
        if results:
            return results
        if fallback == "duckduckgo":
            return _search_duckduckgo(query=query, max_results=max_results)
        return []

    return []


def _search_duckduckgo(query: str, max_results: int) -> list[dict[str, Any]]:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        try:
            from ddgs import DDGS  # type: ignore[no-redef]
        except ImportError:
            return []

    try:
        out: list[dict[str, Any]] = []
        ddgs = DDGS()
        raw = list(ddgs.text(query, max_results=max_results))
        for item in raw:
            out.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("href", ""),
                    "snippet": item.get("body", ""),
                    "source": "duckduckgo",
                }
            )
        return out
    except Exception:
        return []


def _search_tavily(query: str, max_results: int, timeout_seconds: int) -> list[dict[str, Any]]:
    try:
        from tavily import TavilyClient
    except Exception:
        return []

    try:
        start = time.perf_counter()
        client = TavilyClient()
        resp = client.search(query=query, max_results=max_results, search_depth="basic")
        _ = timeout_seconds  # API timeout control is internal; kept for signature consistency.
        if (time.perf_counter() - start) < 0:
            return []
        out: list[dict[str, Any]] = []
        for item in resp.get("results", []):
            out.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("content", ""),
                    "source": "tavily",
                }
            )
        return out
    except Exception:
        return []
