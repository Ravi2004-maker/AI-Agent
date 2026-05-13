"""
=============================================================================
scrape_tool.py â€” Web Scraping and Search Tools for the Agentic Loop
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 4 scraping/search tools:

    1. scrape_fetch: Fetch a page and extract readable text.
    2. scrape_extract_structured: Extract title, description, pricing, features.
    3. scrape_css_selector: Extract text from elements matching a CSS selector.
    4. web_search: Search DuckDuckGo and return results with snippets.

    Unlike browse_tool.py (which uses Playwright), these tools use httpx
    for direct HTTP fetching â€” faster for text extraction but no JavaScript
    rendering.

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers each function.
    - httpx: Async HTTP client for fetching pages.
    - BeautifulSoup: HTML parsing and text extraction.
    - agentic_loop.py: LLM selects these tools for text-heavy tasks.

LEARNING NOTES:
    - BeautifulSoup's .decompose() removes tags and their content.
    - .get_text("\n", strip=True) extracts visible text with newline separators.
    - quote_plus() URL-encodes search queries (spaces become +).
    - DuckDuckGo's HTML endpoint requires no API key.
=============================================================================
"""



from __future__ import annotations

from typing import Any
from urllib.parse import quote_plus

import httpx
from bs4 import BeautifulSoup

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="scrape_fetch",
    description="Fetch a web page via HTTP and return its text content (title, headings, paragraphs, lists).",
    parameters=[
        ToolParameter(name="url", description="The URL to fetch.", type="string"),
        ToolParameter(name="max_chars", description="Max characters to return.", type="integer", required=False, default="5000"),
    ],
    risk_level=RiskLevel.LOW,
    category="scraping",
)
async def scrape_fetch(url: str, max_chars: int = 5000, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Fetch a web page and extract readable text content.

    STRATEGY:
        1. Fetch HTML with httpx (faster than browser for text-only).
        2. Remove noise: <script>, <style>, <nav>, <footer>, <header>.
        3. Extract title from <title> tag.
        4. Get visible text with newline separators.

    LEARNING NOTE:
        tag.decompose() removes the tag AND all its children from the tree.
        This is different from tag.extract() which returns the removed element.
    """
    async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
        response = await client.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; LocalAgent/1.0)"})
        response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    # Remove non-content tags to get cleaner text.
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    text = soup.get_text("\n", strip=True)[:max_chars]
    return {"success": True, "url": url, "title": title, "text": text, "status_code": response.status_code}


@register_tool(
    name="scrape_extract_structured",
    description="Extract structured data (title, description, pricing, features) from a fetched HTML page.",
    parameters=[
        ToolParameter(name="url", description="The source URL.", type="string"),
        ToolParameter(name="html", description="Raw HTML content.", type="string"),
    ],
    risk_level=RiskLevel.LOW,
    category="scraping",
)
async def scrape_extract_structured(url: str, html: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Extract structured fields from HTML using multiple fallback strategies.

    EXTRACTION STRATEGY:
        - Title: <title> â†’ <h1>/<h2> â†’ ""
        - Description: meta[name=description] â†’ meta[property=og:description] â†’ <p> â†’ ""
        - Features: <li> items (up to 10).
        - Pricing: Regex for currency patterns ($, â‚¹, â‚¬).

    LEARNING NOTE:
        Multiple fallbacks are necessary because web pages have inconsistent
        structure. The regex for pricing catches common patterns but may
        miss unconventional formats.
    """
    import re
    soup = BeautifulSoup(html, "html.parser")
    # Title extraction with fallback.
    title_tag = soup.title
    title = title_tag.string.strip() if title_tag and title_tag.string else ""
    if not title:
        h = soup.find(["h1", "h2"])
        title = h.get_text(" ", strip=True) if h else ""
    # Description extraction with fallback.
    desc_tag = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", attrs={"property": "og:description"})
    description = desc_tag.get("content", "").strip() if desc_tag else ""
    if not description:
        p = soup.find("p")
        description = p.get_text(" ", strip=True) if p else ""
    # Features: list items (up to 10).
    features = [li.get_text(" ", strip=True) for li in soup.select("ul li, ol li")[:10] if li.get_text(strip=True)]
    # Pricing: regex for currency patterns.
    text = soup.get_text(" ", strip=True)
    pricing = re.findall(r"(?:\$|â‚¹|â‚¬)\s?\d[\d,]*(?:\.\d{1,2})?", text)[:5]
    return {
        "success": True,
        "name": title,
        "description": description[:500],
        "pricing": pricing,
        "features": features,
        "source_url": url,
    }


@register_tool(
    name="scrape_css_selector",
    description="Extract text from elements matching a CSS selector on a fetched page.",
    parameters=[
        ToolParameter(name="url", description="The URL to fetch.", type="string"),
        ToolParameter(name="selector", description="CSS selector to match elements.", type="string"),
        ToolParameter(name="limit", description="Max elements to return.", type="integer", required=False, default="20"),
    ],
    risk_level=RiskLevel.LOW,
    category="scraping",
)
async def scrape_css_selector(url: str, selector: str, limit: int = 20, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Extract text from elements matching a CSS selector.

    EXAMPLE SELECTORS:
        - "h2.product-title" â†’ all product titles
        - ".price" â†’ all price elements
        - "table.data tr" â†’ all table rows

    Returns element text, tag name, and attributes for each match.
    """
    async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
        response = await client.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; LocalAgent/1.0)"})
        response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    elements = soup.select(selector)[:limit]
    results = [{"text": el.get_text(" ", strip=True)[:500], "tag": el.name, "attrs": dict(el.attrs)} for el in elements]
    return {"success": True, "count": len(results), "elements": results}


@register_tool(
    name="web_search",
    description="Search the web using DuckDuckGo and return result links with snippets.",
    parameters=[
        ToolParameter(name="query", description="Search query.", type="string"),
        ToolParameter(name="max_results", description="Maximum results to return.", type="integer", required=False, default="10"),
    ],
    risk_level=RiskLevel.LOW,
    category="scraping",
)
async def web_search(query: str, max_results: int = 10, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Search the web using DuckDuckGo's HTML endpoint.

    WHY DUCKDUCKGO?
        DuckDuckGo's HTML endpoint doesn't require an API key,
        making it a free, no-setup search provider for the agent.

    LEARNING NOTE:
        quote_plus() encodes the query for URL safety:
        "best AI tools" â†’ "best+AI+tools"
        This prevents injection of special characters into the URL.
    """
    encoded = quote_plus(query)
    url = f"https://duckduckgo.com/html/?q={encoded}"
    async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
        response = await client.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; LocalAgent/1.0)"})
        response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    results: list[dict[str, str]] = []
    for anchor in soup.select("a.result__a, a[href]"):
        href = anchor.get("href", "")
        if href.startswith("http") and href not in [r["url"] for r in results]:
            # Try to find the snippet text near the link.
            snippet_el = anchor.find_next("a", class_="result__snippet") or anchor.find_next("td", class_="result__snippet")
            snippet = snippet_el.get_text(" ", strip=True)[:200] if snippet_el else ""
            results.append({"title": anchor.get_text(strip=True)[:200], "url": href, "snippet": snippet})
        if len(results) >= max_results:
            break
    return {"success": True, "query": query, "results": results, "count": len(results)}


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Four scraping tools: fetch, extract_structured, css_selector, web_search.
#   2. httpx for fast HTTP fetching (no browser overhead).
#   3. BeautifulSoup for HTML parsing and text extraction.
#   4. DuckDuckGo HTML endpoint for free web search (no API key).
#   5. Multiple fallback strategies for field extraction.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   agentic_loop â†’ LLM selects "scrape_fetch" â†’ registry.get("scrape_fetch")
#   â†’ httpx fetch â†’ BeautifulSoup parse â†’ return structured data.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add rate limiting between requests.
#   - Add JavaScript rendering support (for SPAs).
#   - Add JSON-LD and microdata extraction.
#   - Add pagination support (follow "next" links).
# =============================================================================

