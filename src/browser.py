"""
=============================================================================
browser.py — Playwright Browser Automation Manager
=============================================================================

ROLE IN THE SYSTEM:
    This module wraps Playwright to provide browser automation capabilities.
    It manages the full browser lifecycle: profile cloning, cookie persistence,
    stealth injection, network logging, dialog handling, download interception,
    multi-tab management, and graceful shutdown.

    The browser is the agent's "eyes and hands" on the web — it can navigate
    pages, click buttons, fill forms, take screenshots, and download files.

INTERACTIONS WITH OTHER MODULES:
    - orchestrator.py: Creates BrowserManager per run and launches browsers.
    - tools/browse_tool.py: Uses the browser context for navigation/interaction.
    - tools/form_tool.py: Uses the browser for form filling.
    - page_analyzer.py: Receives Playwright pages for analysis.
    - video_tools.py: Uses the browser for media URL discovery.
    - config.py: Uses browser settings (profile path, headless mode).

LEARNING NOTES:
    - Playwright is an async browser automation library (like Selenium but
      faster and more reliable). It controls Chromium, Firefox, or WebKit.
    - Stealth injection hides the fact that the browser is automated, which
      is necessary because many websites block automated browsers.
    - The async context manager (`async with`) ensures the browser is always
      closed, even if an error occurs.
=============================================================================
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from playwright.async_api import BrowserContext, Download, Page, async_playwright

from .config import AgentSettings
from .models import EventLevel
from .run_logger import RunLogger
from .utils import append_jsonl, mirror_tree, write_json


# =========================================================================
# Profile Mirroring Configuration
# =========================================================================
# When cloning a Chrome profile, we exclude these directories/files:
# - Crashpad: crash reports (not needed, takes space)
# - Cache*: various browser caches (large, regenerable)
# - Singleton*, *.lock, LOCK: lock files that prevent concurrent access
#
# WHY CLONE A PROFILE?
#   Real Chrome profiles contain cookies, saved passwords, extensions,
#   and browsing history. By cloning the user's profile, the agent
#   appears as a real user to websites — bypassing bot detection.

PROFILE_IGNORE_PATTERNS = [
    "Crashpad", "Cache", "Code Cache", "GPUCache",
    "ShaderCache", "GrShaderCache", "DawnCache",
    "Singleton*", "*.lock", "LOCK",
]


# =========================================================================
# Stealth JavaScript
# =========================================================================
# This JavaScript is injected into every page to hide automation indicators.
#
# WHY STEALTH?
#   Websites detect automation by checking:
#   - navigator.webdriver: Set to true in automated browsers.
#   - navigator.languages: May be empty or different.
#   - navigator.plugins: Empty in headless browsers.
#   - window.chrome: Missing in non-Chrome browsers.
#   - navigator.maxTouchPoints: 0 in desktop automation.
#
#   By overriding these properties, the agent appears as a regular
#   Chrome browser. This is essential for websites that block bots
#   (e-commerce, banking, social media).

STEALTH_JS = """
Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
Object.defineProperty(navigator, 'languages', {get: () => ['en-US', 'en']});
Object.defineProperty(navigator, 'plugins', {get: () => [1, 2, 3, 4, 5]});
window.chrome = {runtime: {}};
Object.defineProperty(navigator, 'maxTouchPoints', {get: () => 0});
delete navigator.__proto__.webdriver;
"""


class BrowserManager:
    """
    Manages Playwright browser instances with stealth, cookies, and logging.

    USAGE:
        browser_manager = BrowserManager(settings, logger, network_dir)
        async with browser_manager.launch() as context:
            page = await browser_manager.new_page(context, "https://example.com")
            title = await page.title()
            await browser_manager.save_cookies(context)

    FEATURES:
        - Profile mirroring (clone user's Chrome profile)
        - Cookie persistence (save/load across runs)
        - Stealth injection (hide automation indicators)
        - Network logging (all requests/responses to JSONL)
        - Dialog auto-dismiss (alerts, confirms, prompts)
        - Download interception (save browser-triggered downloads)
        - Multi-tab management (named tabs via tab_id)
        - Iframe support (enter/interact with iframes)
    """

    def __init__(self, settings: AgentSettings, logger: RunLogger, network_dir: Path):
        """
        Args:
            settings: AgentSettings with browser configuration.
            logger: RunLogger for event recording.
            network_dir: Directory for network request/response logs.
        """
        self.settings = settings
        self.logger = logger
        self.network_dir = network_dir
        # Multi-tab management: tab_id → Page mapping.
        self._pages: dict[str, Page] = {}
        # Track browser-triggered downloads.
        self._downloads: list[dict[str, str]] = []

    def prepare_profile(self) -> Path:
        """
        Prepare the browser profile directory.

        If a source profile is configured, it's MIRRORED (copied) to the
        cache directory. This ensures the original profile is never modified.

        Returns:
            Path to the prepared profile directory.
        """
        target = self.settings.browser_profile_dir
        source = self.settings.agent_browser_profile_source
        if source:
            self.logger.event(
                "browser.profile_mirror",
                "Mirroring browser profile for safe automation use.",
                source=str(source), target=str(target),
            )
            mirror_tree(source, target, ignore_patterns=PROFILE_IGNORE_PATTERNS)
        target.mkdir(parents=True, exist_ok=True)
        return target

    @property
    def cookies_path(self) -> Path:
        """Path to the persisted cookies file."""
        return self.settings.cache_dir / "cookies.json"

    async def save_cookies(self, context: BrowserContext) -> None:
        """
        Persist cookies to disk for cross-run session continuity.

        WHY SAVE COOKIES?
            Cookies contain session tokens, preferences, and login state.
            By saving them, the agent can resume authenticated sessions
            in future runs without re-logging in.
        """
        try:
            cookies = await context.cookies()
            write_json(self.cookies_path, {"cookies": [dict(c) for c in cookies]})
            self.logger.event("browser.cookies_saved", f"Saved {len(cookies)} cookies.")
        except Exception as exc:
            self.logger.event("browser.cookies_save_error", str(exc), level=EventLevel.WARNING)

    async def load_cookies(self, context: BrowserContext) -> None:
        """
        Restore previously saved cookies into the browser context.

        Silently handles missing or corrupt cookie files.
        """
        if not self.cookies_path.exists():
            return
        try:
            data = json.loads(self.cookies_path.read_text(encoding="utf-8"))
            cookies = data.get("cookies", [])
            if cookies:
                await context.add_cookies(cookies)
                self.logger.event("browser.cookies_loaded", f"Loaded {len(cookies)} cookies.")
        except Exception as exc:
            self.logger.event("browser.cookies_load_error", str(exc), level=EventLevel.WARNING)

    @asynccontextmanager
    async def launch(self) -> AsyncIterator[BrowserContext]:
        """
        Launch a browser context as an async context manager.

        This is the PRIMARY entry point for browser usage. The context
        manager ensures proper cleanup (save cookies, close browser)
        even if an error occurs.

        YIELDS:
            A Playwright BrowserContext with stealth, logging, and handlers.

        USAGE:
            async with browser_manager.launch() as context:
                page = await browser_manager.new_page(context, "https://example.com")
                # ... do stuff ...
            # Browser is automatically closed here.

        LAUNCH STRATEGY:
            1. Try launching with full options (channel, viewport, locale).
            2. If that fails, fall back to minimal options.
            This handles environments where Chrome isn't installed
            (falls back to Playwright's bundled Chromium).
        """
        user_data_dir = self.prepare_profile()
        playwright = await async_playwright().start()
        context = None
        try:
            # Try full launch with system Chrome.
            try:
                context = await playwright.chromium.launch_persistent_context(
                    user_data_dir=str(user_data_dir),
                    channel=self.settings.agent_browser_channel,
                    headless=self.settings.agent_headless,
                    accept_downloads=True,
                    args=["--disable-blink-features=AutomationControlled"],
                    viewport={"width": 1920, "height": 1080},
                    locale="en-US",
                )
            except Exception:
                # Fallback: minimal launch with bundled Chromium.
                context = await playwright.chromium.launch_persistent_context(
                    user_data_dir=str(user_data_dir),
                    headless=self.settings.agent_headless,
                    accept_downloads=True,
                    args=["--disable-blink-features=AutomationControlled"],
                )

            # Inject stealth JS to hide automation indicators.
            await context.add_init_script(STEALTH_JS)
            # Restore cookies from previous runs.
            await self.load_cookies(context)
            # Attach event handlers for network logging, dialogs, and downloads.
            self._attach_network_logging(context)
            self._attach_dialog_handler(context)
            self._attach_download_handler(context)
            yield context
        finally:
            # Cleanup: save cookies and close browser.
            if context:
                await self.save_cookies(context)
                try:
                    await context.close()
                except Exception:
                    pass
            await playwright.stop()

    def _attach_network_logging(self, context: BrowserContext) -> None:
        """
        Attach event handlers to log all network requests and responses.

        This creates a complete network trace in JSONL format, useful for:
        - Debugging (what did the page request?).
        - Security auditing (what data was sent?).
        - Media URL discovery (video_tools.py reads these logs).
        """
        requests_path = self.network_dir / "requests.jsonl"
        responses_path = self.network_dir / "responses.jsonl"

        def on_request(request: Any) -> None:
            append_jsonl(requests_path, {
                "method": request.method, "url": request.url,
                "resource_type": request.resource_type, "headers": request.headers,
            })

        async def on_response(response: Any) -> None:
            try:
                headers = await response.all_headers()
            except Exception:
                headers = {}
            append_jsonl(responses_path, {
                "url": response.url, "status": response.status, "headers": headers,
            })

        context.on("request", on_request)
        # asyncio.create_task ensures the async handler doesn't block.
        context.on("response", lambda r: asyncio.create_task(on_response(r)))

    def _attach_dialog_handler(self, context: BrowserContext) -> None:
        """
        Auto-dismiss browser dialogs (alerts, confirms, prompts).

        WHY AUTO-DISMISS?
            Dialogs block page interaction. If the agent encounters an
            unexpected alert, it would hang forever. Auto-dismissing
            prevents this while logging the dialog for debugging.
        """
        async def handle_page(page: Page) -> None:
            page.on("dialog", lambda d: asyncio.create_task(self._dismiss_dialog(d)))
            page.on("crash", lambda: self.logger.event("browser.page_crash", "Page crashed.", level=EventLevel.ERROR))

        context.on("page", lambda page: asyncio.create_task(handle_page(page)))

    def _attach_download_handler(self, context: BrowserContext) -> None:
        """
        Intercept browser-triggered downloads and save them.

        WHY INTERCEPT?
            Some downloads are triggered by JavaScript (not direct URLs).
            Playwright's download event captures these and lets us save
            them to the downloads directory.
        """
        async def handle_download(download: Download) -> None:
            suggested = download.suggested_filename
            target = self.settings.downloads_dir / suggested
            try:
                await download.save_as(str(target))
                record = {"filename": suggested, "path": str(target), "url": download.url}
                self._downloads.append(record)
                self.logger.event("browser.download_complete", f"Downloaded: {suggested}", url=download.url)
            except Exception as exc:
                self.logger.event("browser.download_error", f"Download failed: {exc}", level=EventLevel.WARNING)

        context.on("page", lambda page: page.on("download", lambda d: asyncio.create_task(handle_download(d))))

    async def _dismiss_dialog(self, dialog: Any) -> None:
        """Dismiss a browser dialog and log it."""
        self.logger.event("browser.dialog", f"Auto-dismissed: {dialog.type} -- {dialog.message[:100]}")
        try:
            await dialog.dismiss()
        except Exception:
            pass

    async def new_page(self, context: BrowserContext, url: str | None = None, *, tab_id: str = "default") -> Page:
        """
        Create a new browser tab, optionally navigating to a URL.

        MULTI-TAB MANAGEMENT:
            Pages are tracked by tab_id (default: "default"). This allows
            tools to work with multiple tabs simultaneously and switch
            between them using get_page(tab_id).

        NAVIGATION STRATEGY:
            1. Try domcontentloaded (fast, waits for HTML parse).
            2. If that fails, try commit (fastest, waits for first byte).
            This handles slow or unresponsive pages gracefully.

        Args:
            context: The browser context to create the page in.
            url: Optional URL to navigate to.
            tab_id: Identifier for this tab (for multi-tab management).

        Returns:
            The newly created Playwright Page.
        """
        page = await context.new_page()
        page.on("crash", lambda: self.logger.event("browser.page_crash", "Page crashed.", level=EventLevel.ERROR))
        self._pages[tab_id] = page
        if url:
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            except Exception as exc:
                self.logger.event("browser.navigate_error", f"Navigation failed: {exc}, retrying...")
                try:
                    await page.goto(url, wait_until="commit", timeout=15_000)
                except Exception:
                    pass
        return page

    def get_page(self, tab_id: str = "default") -> Page | None:
        """
        Get an existing page by tab ID for multi-tab management.

        Args:
            tab_id: The tab identifier (default: "default").

        Returns:
            The Page if it exists, or None.
        """
        return self._pages.get(tab_id)

    async def switch_to_iframe(self, page: Page, selector: str) -> Any:
        """
        Enter an iframe context for interaction.

        WHY IFRAME SUPPORT?
            Many websites embed forms, widgets, and content in iframes
            (e.g., payment forms, embedded videos, third-party widgets).
            To interact with iframe content, you must switch to the
            iframe's context first.

        Args:
            page: The page containing the iframe.
            selector: CSS selector for the iframe element.

        Returns:
            A FrameLocator for interacting with the iframe.
        """
        frame_locator = page.frame_locator(selector)
        self.logger.event("browser.iframe_enter", f"Entering iframe: {selector}")
        return frame_locator

    async def close_page(self, tab_id: str = "default") -> None:
        """
        Close a specific tab by ID.

        Args:
            tab_id: The tab to close (default: "default").
        """
        page = self._pages.pop(tab_id, None)
        if page:
            await page.close()


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Browser automation is the agent's "eyes and hands" on the web.
#   2. Stealth injection is essential for bypassing bot detection.
#   3. Cookie persistence enables session continuity across runs.
#   4. Network logging provides a complete request/response trace.
#   5. The async context manager ensures proper cleanup.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   The orchestrator creates a BrowserManager per run. The agentic loop
#   and specialized services (form, video) use it to interact with
#   web pages. The page_analyzer receives Playwright pages for analysis.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add proxy support for IP rotation.
#   - Add screenshot-on-error for debugging.
#   - Consider browser pool for concurrent page operations.
#   - Add CAPTCHA detection and handling.
#   - Add mobile device emulation support.
# =============================================================================
