"""
=============================================================================
video_tools.py — Video/Media Download Service
=============================================================================

ROLE IN THE SYSTEM:
    This module discovers and downloads media files (videos, audio)
    from web pages. It uses a multi-strategy approach:

    1. HTML Analysis: Extract media URLs from <video>, <source>, <a> tags
       and inline scripts using BeautifulSoup and regex.
    2. Network Interception: Monitor network responses for media content
       types (video/mp4, etc.).
    3. BFS Crawling: Follow same-domain links to discover more pages
       with media.

    Downloads use resumable HTTP (Range headers) with SHA-256 hashing
    for deduplication.

INTERACTIONS WITH OTHER MODULES:
    - orchestrator.py: Dispatches VIDEO_DOWNLOAD tasks here.
    - browser.py: Uses BrowserManager for page crawling.
    - artifact_store.py: Registers DOM snapshots and downloads.

LEARNING NOTES:
    - BeautifulSoup parses HTML into a navigable tree structure.
    - Resumable downloads use HTTP Range headers to continue from
      where they left off (critical for large files).
    - SHA-256 hashing enables content-based deduplication.
=============================================================================
"""

from __future__ import annotations

import asyncio
import re
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from playwright.async_api import Page
from tenacity import retry, stop_after_attempt, wait_fixed

from .artifact_store import ArtifactStore
from .browser import BrowserManager
from .models import ArtifactKind, DownloadRecord, RunContext, TaskRequest
from .run_logger import RunLogger
from .utils import new_id, resolve_url, safe_filename_from_url, sha256_file, slugify, write_json


# File extensions that indicate direct media files.
VIDEO_EXTENSIONS = (".mp4", ".webm", ".mov", ".m4v", ".avi", ".mkv")


def is_direct_media_url(url: str, content_type: str | None = None) -> bool:
    """
    Check if a URL points directly to a media file.

    Checks both file extension and Content-Type header.

    Args:
        url: The URL to check.
        content_type: Optional HTTP Content-Type header.

    Returns:
        True if the URL is a direct media link.
    """
    lowered = url.lower()
    if lowered.endswith(VIDEO_EXTENSIONS):
        return True
    return bool(content_type and content_type.lower().startswith("video/"))


def extract_media_urls_from_html(base_url: str, html: str) -> set[str]:
    """
    Extract media URLs from HTML using BeautifulSoup and regex.

    STRATEGIES:
        1. <video> and <source> tags: Direct media references.
        2. <a> tags with media extensions: Download links.
        3. <script> tags: JavaScript may contain media URLs.
        4. Regex patterns: src/file/url assignments in inline code.

    Args:
        base_url: The page URL (for resolving relative URLs).
        html: The HTML content to parse.

    Returns:
        Set of absolute media URLs.
    """
    soup = BeautifulSoup(html, "html.parser")
    urls: set[str] = set()
    # Strategy 1: Check video, source, link, and script tags.
    for tag in soup.select("video, source, a[href], script"):
        candidate = tag.get("src") or tag.get("href")
        if candidate and is_direct_media_url(candidate):
            urls.add(resolve_url(base_url, candidate))
        # Strategy 3: Extract URLs from script content.
        if tag.name == "script":
            script_text = tag.string or tag.get_text(" ", strip=True)
            for match in re.findall(r"https?://[^\"'\s]+(?:mp4|webm|mov|m4v|avi|mkv)", script_text, flags=re.IGNORECASE):
                urls.add(match)
    # Strategy 4: Regex for src/file/url assignments.
    for match in re.findall(r"(?:src|file|url)\s*[:=]\s*[\"']([^\"']+\.(?:mp4|webm|mov|m4v|avi|mkv))", html, flags=re.IGNORECASE):
        urls.add(resolve_url(base_url, match))
    return urls


class VideoDownloadService:
    """
    Discovers and downloads media files from web pages.

    USAGE:
        service = VideoDownloadService(browser_manager, artifact_store, logger)
        result = await service.fetch(context, task)
    """

    def __init__(self, browser_manager: BrowserManager, artifact_store: ArtifactStore, logger: RunLogger):
        self.browser_manager = browser_manager
        self.artifact_store = artifact_store
        self.logger = logger

    async def fetch(self, context: RunContext, task: TaskRequest) -> dict[str, Any]:
        """
        Discover and download media files from the target URL.

        WORKFLOW:
            1. BFS crawl: Visit pages, extract media URLs from HTML and network.
            2. Follow same-domain links up to max_pages.
            3. Download all discovered media files.
            4. Write download manifest.

        Args:
            context: The run context.
            task: The task request.

        Returns:
            Dict with download count and manifest path.
        """
        seen_pages: set[str] = set()
        media_urls: set[str] = set()
        page_queue = deque([task.url] if task.url else [])

        # BFS crawl to discover media URLs.
        async with self.browser_manager.launch() as browser_context:
            while page_queue and len(seen_pages) < task.max_pages:
                page_url = page_queue.popleft()
                if not page_url or page_url in seen_pages:
                    continue
                seen_pages.add(page_url)
                page = await self.browser_manager.new_page(browser_context, page_url)
                html = await page.content()
                # Save DOM snapshot as artifact.
                dom_path = Path(context.dom_dir) / f"{slugify(urlparse(page_url).path or 'root')}.html"
                dom_path.write_text(html, encoding="utf-8")
                self.artifact_store.register(context, ArtifactKind.DOM, dom_path, source_url=page_url)
                # Extract media URLs from HTML.
                extracted = extract_media_urls_from_html(page_url, html)
                media_urls.update(extracted)
                # Also check network responses for media.
                media_urls.update(await self._discover_media_from_network(page))
                # Follow same-domain links.
                for href in await page.locator("a[href]").evaluate_all(
                    "(nodes) => nodes.map((node) => node.href).filter(Boolean)"
                ):
                    if urlparse(href).netloc == urlparse(task.url or href).netloc and href not in seen_pages:
                        page_queue.append(href)
                await page.close()

        # Download all discovered media files.
        download_dir = Path(task.output_dir or context.exports_dir)
        download_dir.mkdir(parents=True, exist_ok=True)
        records: list[DownloadRecord] = []
        for media_url in sorted(media_urls):
            record = await self._download_one(context, download_dir, task.url or media_url, media_url)
            records.append(record)

        # Write download manifest.
        manifest_path = Path(context.exports_dir) / "downloads.json"
        write_json(manifest_path, {"downloads": [record.model_dump(mode="json") for record in records]})
        self.artifact_store.register(context, ArtifactKind.EXPORT, manifest_path, purpose="download_manifest")
        return {"downloads": len(records), "manifest_path": str(manifest_path)}

    async def _discover_media_from_network(self, page: Page) -> set[str]:
        """
        Monitor network responses for media content types.

        WHY NETWORK MONITORING?
            Some media is loaded dynamically via JavaScript (not in HTML).
            By monitoring network responses, we catch media URLs that
            HTML analysis alone would miss.

        Args:
            page: The Playwright page to monitor.

        Returns:
            Set of media URLs found in network responses.
        """
        self.logger.tool_call("video", "discover_media_from_network")
        urls: set[str] = set()
        responses: list[tuple[str, str]] = []

        async def capture(response: Any) -> None:
            try:
                headers = await response.all_headers()
            except Exception:
                headers = {}
            responses.append((response.url, headers.get("content-type", "")))

        page.on("response", lambda response: asyncio.create_task(capture(response)))
        await page.wait_for_load_state("networkidle", timeout=5_000)
        for url, content_type in responses:
            if is_direct_media_url(url, content_type):
                urls.add(url)
        return urls

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
    async def _download_one(self, context: RunContext, download_dir: Path, source_page: str, media_url: str) -> DownloadRecord:
        """
        Download a single media file with resumable HTTP and deduplication.

        RESUMABLE DOWNLOADS:
            Uses HTTP Range headers to resume interrupted downloads.
            If a .part file exists, it continues from where it left off.

        Args:
            context: The run context.
            download_dir: Where to save the file.
            source_page: The page that contained the media link.
            media_url: The direct URL of the media file.

        Returns:
            A DownloadRecord with file metadata.
        """
        self.logger.event("video.download_start", "Downloading media file.", media_url=media_url)
        filename = safe_filename_from_url(media_url, fallback_extension=".mp4")
        target = download_dir / filename
        part_path = target.with_suffix(target.suffix + ".part")
        headers = {}
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        if existing_bytes:
            headers["Range"] = f"bytes={existing_bytes}-"
        async with httpx.AsyncClient(follow_redirects=True, timeout=120) as client:
            async with client.stream("GET", media_url, headers=headers) as response:
                response.raise_for_status()
                # If server supports Range requests (206), append to existing.
                mode = "ab" if response.status_code == 206 and existing_bytes else "wb"
                with part_path.open(mode) as handle:
                    async for chunk in response.aiter_bytes():
                        handle.write(chunk)
        # Rename .part to final filename.
        part_path.replace(target)
        digest = sha256_file(target)
        record = DownloadRecord(
            record_id=new_id("download"),
            source_page=source_page,
            media_url=media_url,
            filename=target.name,
            status="downloaded",
            sha256=digest,
            file_size=target.stat().st_size,
        )
        self.artifact_store.register(context, ArtifactKind.DOWNLOAD, target, source_page=source_page, media_url=media_url)
        return record


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Multi-strategy media discovery: HTML + network + regex.
#   2. BFS crawling discovers media across multiple pages.
#   3. Resumable downloads with HTTP Range headers.
#   4. SHA-256 hashing for content-based deduplication.
#   5. tenacity @retry for resilient downloads.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   orchestrator._run_video() → VideoDownloadService.fetch()
#   The service uses BrowserManager for crawling and ArtifactStore
#   for persisting DOM snapshots and downloads.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add progress bars for large downloads.
#   - Add bandwidth throttling.
#   - Support HLS/DASH streaming protocols.
#   - Add parallel downloads for speed.
# =============================================================================
