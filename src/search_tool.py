"""
=============================================================================
search_tool.py — Enhanced Real-Time Web Search Tools
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 2 enhanced search tools:

    1. web_search_and_read: Search + fetch top results + extract content.
    2. web_search_news: Search for recent news articles.

    These tools give the agent real-time access to information —
    making it capable of answering questions about current events,
    researching topics, and finding specific information online.

    Unlike the basic web_search tool (which only returns snippets),
    these tools actually READ the content of search results, giving
    the agent deeper understanding — similar to Perplexity AI.

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers each function.
    - httpx: Async HTTP client for fetching search results and pages.
    - BeautifulSoup: HTML parsing for content extraction.
    - model_router: (via _context) for LLM summarization.
    - agentic_loop.py: LLM selects these for research tasks.
=============================================================================
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote_plus

import httpx
from bs4 import BeautifulSoup

from ..models import RiskLevel, ToolParameter
from . import register_tool


async def _fetch_and_extract(url: str, max_chars: int = 3000) -> dict[str, str]:
    """
    Fetch a URL and extract readable text content.

    Returns dict with 'title', 'text', and 'success' keys.
    """
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=15) as client:
            response = await client.get(url, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            })
            response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "iframe"]):
            tag.decompose()
        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        text = soup.get_text("\n", strip=True)[:max_chars]
        return {"success": True, "title": title, "text": text, "url": url}
    except Exception as exc:
        return {"success": False, "title": "", "text": f"Failed to fetch: {exc}", "url": url}


async def _search_duckduckgo(query: str, max_results: int = 10) -> list[dict[str, str]]:
    """
    Search DuckDuckGo and return structured results.
    """
    encoded = quote_plus(query)
    url = f"https://duckduckgo.com/html/?q={encoded}"
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
            response = await client.get(url, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            })
            response.raise_for_status()
    except Exception:
        return []

    soup = BeautifulSoup(response.text, "html.parser")
    results: list[dict[str, str]] = []
    seen_urls = set()

    for anchor in soup.select("a.result__a, a[href]"):
        href = anchor.get("href", "")
        if href.startswith("http") and href not in seen_urls and "duckduckgo.com" not in href:
            seen_urls.add(href)
            snippet_el = (
                anchor.find_next("a", class_="result__snippet")
                or anchor.find_next("td", class_="result__snippet")
            )
            snippet = snippet_el.get_text(" ", strip=True)[:300] if snippet_el else ""
            results.append({
                "title": anchor.get_text(strip=True)[:200],
                "url": href,
                "snippet": snippet,
            })
        if len(results) >= max_results:
            break

    return results


@register_tool(
    name="web_search_and_read",
    description="Search the web and read the top results for detailed information. Returns search results with full page content extracted. Use for research, fact-checking, and finding detailed information.",
    parameters=[
        ToolParameter(name="query", description="Search query.", type="string"),
        ToolParameter(name="num_results", description="Number of results to fetch and read (default 3, max 5).", type="integer", required=False, default="3"),
    ],
    risk_level=RiskLevel.LOW,
    category="search",
)
async def web_search_and_read(query: str, num_results: int = 3, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Search the web, fetch top results, and extract their content.

    STRATEGY:
        1. Search DuckDuckGo for the query.
        2. Fetch the top N results.
        3. Extract readable text from each page.
        4. Return structured results with full content.

    This is like a mini-Perplexity — the agent gets ACTUAL page content,
    not just snippets, enabling deeper understanding and better answers.
    """
    num_results = min(max(num_results, 1), 5)

    # Step 1: Search
    search_results = await _search_duckduckgo(query, max_results=num_results + 2)
    if not search_results:
        return {"success": False, "query": query, "error": "No search results found."}

    # Step 2: Fetch and extract content from top results
    detailed_results = []
    for result in search_results[:num_results]:
        content = await _fetch_and_extract(result["url"], max_chars=3000)
        detailed_results.append({
            "title": content.get("title") or result["title"],
            "url": result["url"],
            "snippet": result.get("snippet", ""),
            "content": content.get("text", "")[:3000],
            "fetch_success": content.get("success", False),
        })

    return {
        "success": True,
        "query": query,
        "results_count": len(detailed_results),
        "results": detailed_results,
    }


@register_tool(
    name="web_search_news",
    description="Search for recent news articles on a topic. Returns news results with headlines and summaries.",
    parameters=[
        ToolParameter(name="query", description="News search query.", type="string"),
        ToolParameter(name="max_results", description="Maximum results to return (default 5).", type="integer", required=False, default="5"),
    ],
    risk_level=RiskLevel.LOW,
    category="search",
)
async def web_search_news(query: str, max_results: int = 5, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Search for recent news articles.

    Uses DuckDuckGo's news search to find current articles.
    """
    encoded = quote_plus(query)
    url = f"https://duckduckgo.com/html/?q={encoded}+news&df=w&kl=us-en"

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
            response = await client.get(url, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            })
            response.raise_for_status()
    except Exception as exc:
        return {"success": False, "query": query, "error": str(exc)}

    soup = BeautifulSoup(response.text, "html.parser")
    results: list[dict[str, str]] = []
    seen = set()

    for anchor in soup.select("a.result__a, a[href]"):
        href = anchor.get("href", "")
        if href.startswith("http") and href not in seen and "duckduckgo.com" not in href:
            seen.add(href)
            snippet_el = (
                anchor.find_next("a", class_="result__snippet")
                or anchor.find_next("td", class_="result__snippet")
            )
            snippet = snippet_el.get_text(" ", strip=True)[:300] if snippet_el else ""
            results.append({
                "title": anchor.get_text(strip=True)[:200],
                "url": href,
                "snippet": snippet,
            })
        if len(results) >= max_results:
            break

    return {
        "success": True,
        "query": query,
        "results": results,
        "count": len(results),
    }
