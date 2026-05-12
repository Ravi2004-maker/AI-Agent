"""
=============================================================================
scrape_tools.py — Web Scraping Service with Structured Data Extraction
=============================================================================

ROLE IN THE SYSTEM:
    This module scrapes web pages and extracts structured data (title,
    description, pricing, features) using BeautifulSoup. It supports:

    1. URL Discovery: Uses DuckDuckGo search to find relevant pages.
    2. HTML Fetching: Uses httpx for fast, async HTTP requests.
    3. Structured Extraction: Extracts common fields (name, description,
       pricing, features) from HTML.
    4. Export: Saves datasets as JSON or CSV.

    Unlike video_tools, this service does NOT use a browser — it fetches
    HTML directly with httpx, which is much faster for text extraction.

INTERACTIONS WITH OTHER MODULES:
    - orchestrator.py: Dispatches SCRAPING tasks here.
    - artifact_store.py: Registers raw HTML and exported datasets.

LEARNING NOTES:
    - BeautifulSoup is a Python library for parsing HTML/XML.
    - httpx is an async HTTP client (like requests but async).
    - DuckDuckGo's HTML endpoint provides search results without an API key.
=============================================================================
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import httpx
from bs4 import BeautifulSoup

from .artifact_store import ArtifactStore
from .models import ArtifactKind, OutputFormat, RunContext, ScrapeRecord, TaskRequest
from .run_logger import RunLogger
from .utils import new_id, slugify, write_json


def extract_structured_fields(url: str, html: str) -> dict[str, Any]:
    """
    Extract structured fields from HTML using BeautifulSoup.

    Extracts:
    - name: From <title> or first <h1>/<h2>.
    - description: From meta description or first <p>.
    - pricing: Regex for currency patterns ($, ₹, €).
    - features: Text from <li> items (up to 5).
    - source_url: The original URL.

    WHY REGEX FOR PRICING?
        Pricing is notoriously hard to extract because it's embedded in
        free-text content. Regex catches common patterns like "$29.99",
        "₹1,500", "€49.00" but may miss unconventional formats.

    Args:
        url: The source URL (stored in the result).
        html: The HTML content to parse.

    Returns:
        Dict with name, description, pricing, features, source_url.
    """
    soup = BeautifulSoup(html, "html.parser")
    # Title: prefer <title>, fallback to first heading.
    title = (soup.title.string.strip() if soup.title and soup.title.string else "") or (
        soup.find(["h1", "h2"]).get_text(" ", strip=True) if soup.find(["h1", "h2"]) else ""
    )
    # Description: prefer meta tag, fallback to first paragraph.
    description_tag = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", attrs={"property": "og:description"})
    description = description_tag.get("content", "").strip() if description_tag else ""
    if not description:
        paragraph = soup.find("p")
        description = paragraph.get_text(" ", strip=True) if paragraph else ""
    # Features: list items (up to 5).
    features = [
        item.get_text(" ", strip=True)
        for item in soup.select("ul li, ol li")[:5]
        if item.get_text(" ", strip=True)
    ]
    # Pricing: regex for currency patterns.
    text = soup.get_text(" ", strip=True)
    pricing_matches = re.findall(r"(?:\$|₹|€)\s?\d[\d,]*(?:\.\d{1,2})?", text)
    return {
        "name": title,
        "description": description,
        "pricing": pricing_matches[:3],
        "features": features,
        "source_url": url,
    }


class ScrapingService:
    """
    Scrapes web pages and exports structured datasets.

    USAGE:
        service = ScrapingService(artifact_store, logger)
        result = await service.run(context, task)
    """

    def __init__(self, artifact_store: ArtifactStore, logger: RunLogger):
        self.artifact_store = artifact_store
        self.logger = logger

    async def run(self, context: RunContext, task: TaskRequest) -> dict[str, Any]:
        """
        Execute a scraping task.

        WORKFLOW:
            1. Discover source URLs (from seed_urls or DuckDuckGo search).
            2. Fetch each page with httpx.
            3. Extract structured fields from each page.
            4. Export as JSON or CSV.
            5. Write summary.

        Args:
            context: The run context.
            task: The task request.

        Returns:
            Dict with record count, dataset path, and summary path.
        """
        sources = task.seed_urls or await self._discover_sources(task.prompt or "", task.limit)
        records: list[ScrapeRecord] = []
        raw_dir = Path(context.artifacts_dir) / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
            for url in sources[: task.limit]:
                self.logger.event("scrape.fetch", "Fetching source page.", source_url=url)
                response = await client.get(url)
                response.raise_for_status()
                # Save raw HTML as artifact.
                raw_path = raw_dir / f"{slugify(url)}.html"
                raw_path.write_text(response.text, encoding="utf-8")
                self.artifact_store.register(context, ArtifactKind.OTHER, raw_path, source_url=url, purpose="raw_html")
                # Extract structured fields.
                fields = extract_structured_fields(url, response.text)
                records.append(
                    ScrapeRecord(
                        record_id=new_id("scrape"),
                        source_url=url,
                        fields=fields,
                    )
                )

        # Export dataset in the requested format.
        export_path = Path(context.exports_dir) / f"dataset.{task.output_format.value}"
        if task.output_format == OutputFormat.JSON:
            write_json(export_path, {"records": [record.model_dump(mode="json") for record in records]})
        else:
            self._write_csv(export_path, records)
        self.artifact_store.register(context, ArtifactKind.EXPORT, export_path, purpose="scrape_dataset")

        # Write summary.
        summary_path = Path(context.exports_dir) / "summary.json"
        write_json(
            summary_path,
            {
                "record_count": len(records),
                "source_count": len(sources),
                "sources": sources[: task.limit],
            },
        )
        self.artifact_store.register(context, ArtifactKind.EXPORT, summary_path, purpose="scrape_summary")
        return {"records": len(records), "dataset_path": str(export_path), "summary_path": str(summary_path)}

    async def _discover_sources(self, prompt: str, limit: int) -> list[str]:
        """
        Discover source URLs using DuckDuckGo search.

        WHY DUCKDUCKGO?
            DuckDuckGo's HTML endpoint doesn't require an API key,
            making it a free, no-setup search provider for the agent.

        Args:
            prompt: The search query.
            limit: Maximum results to return.

        Returns:
            List of URLs from search results.
        """
        query = quote_plus(prompt or "best AI tools")
        url = f"https://duckduckgo.com/html/?q={query}"
        async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
            response = await client.get(url)
            response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        sources: list[str] = []
        for anchor in soup.select("a.result__a, a[href]"):
            href = anchor.get("href")
            if href and href.startswith("http") and href not in sources:
                sources.append(href)
            if len(sources) >= limit:
                break
        return sources

    def _write_csv(self, path: Path, records: list[ScrapeRecord]) -> None:
        """Write scrape records to a CSV file."""
        fieldnames = ["record_id", "source_url", "name", "description", "pricing", "features"]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for record in records:
                writer.writerow(
                    {
                        "record_id": record.record_id,
                        "source_url": record.source_url,
                        "name": record.fields.get("name"),
                        "description": record.fields.get("description"),
                        "pricing": " | ".join(record.fields.get("pricing", [])),
                        "features": " | ".join(record.fields.get("features", [])),
                    }
                )


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. BeautifulSoup + httpx is a fast, browser-free scraping stack.
#   2. DuckDuckGo HTML endpoint provides free search without API keys.
#   3. Structured extraction uses multiple strategies (meta tags, headings,
#      paragraphs, list items, regex for pricing).
#   4. Raw HTML is saved as an artifact for re-processing.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   orchestrator._run_scrape() → ScrapingService.run()
#   The service uses httpx for fetching (no browser needed) and
#   ArtifactStore for persisting raw HTML and exported datasets.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add JavaScript rendering (for SPA pages).
#   - Add rate limiting between requests.
#   - Add structured data extraction (JSON-LD, microdata).
#   - Support pagination (next page links).
# =============================================================================
