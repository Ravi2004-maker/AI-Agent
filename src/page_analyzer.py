"""
=============================================================================
page_analyzer.py â€” Semantic Page Analysis for the Agentic Loop
=============================================================================

ROLE IN THE SYSTEM:
    This module extracts semantic information from web pages, making
    them understandable to the LLM. It provides:

    1. Accessibility Tree: Interactive elements (buttons, links, inputs)
       and landmarks (nav, main, footer) as structured data.
    2. LLM-Friendly Description: Compact text summary of the page.
    3. Loading Detection: Whether the page is still loading (spinners,
       skeletons, progress bars).
    4. Form Detection: All forms with their fields and CAPTCHA presence.
    5. Table Extraction: Headers and row counts from HTML tables.
    6. Page Diffing: Detect changes between two page states.
    7. Iframe Detection: List all iframes on the page.

    This is the "perception" layer â€” it converts raw DOM into structured
    data that the LLM can reason about.

INTERACTIONS WITH OTHER MODULES:
    - tools/browse_tool.py: Uses describe_for_llm() for page summaries.
    - agentic_loop.py: Indirectly through browse tools.
    - form_tools.py: Uses detect_forms() for form analysis.
    - browser.py: Receives Playwright pages.

LEARNING NOTES:
    - The accessibility tree is based on ARIA roles and semantic HTML tags.
    - JavaScript evaluation (page.evaluate) runs code IN the browser,
      giving access to the full DOM API.
    - Page diffing uses MD5 hashing for fast change detection.
=============================================================================
"""



from __future__ import annotations

import hashlib
from typing import Any

from playwright.async_api import Page

from .run_logger import RunLogger


class PageAnalyzer:
    """
    Extract semantic structure from a Playwright page.

    USAGE:
        analyzer = PageAnalyzer(logger)
        tree = await analyzer.accessibility_tree(page)
        description = await analyzer.describe_for_llm(page)
        loading = await analyzer.detect_loading(page)
    """

    def __init__(self, logger: RunLogger) -> None:
        self.logger = logger
        # Stores the last page snapshot for diffing.
        self._last_snapshot: str = ""

    async def accessibility_tree(self, page: Page, *, max_nodes: int = 200) -> list[dict[str, Any]]:
        """
        Return a simplified accessibility tree of interactive and semantic elements.

        This runs JavaScript IN the browser to walk the DOM tree and extract:
        - Interactive elements: links, buttons, inputs, selects, textareas.
        - Landmark elements: nav, main, header, footer, aside, section.
        - For each element: tag, role, text, name, id, type, href, visibility.

        WHY ACCESSIBILITY TREE?
            The raw DOM is too verbose for LLMs (thousands of divs, spans).
            The accessibility tree filters to only the elements that matter
            for interaction â€” buttons you can click, inputs you can type in,
            landmarks that organize the page. This is similar to how screen
            readers "see" a page.

        Args:
            page: The Playwright page to analyze.
            max_nodes: Maximum elements to return (prevents context overflow).

        Returns:
            List of dicts, each representing an interactive/landmark element.
        """
        tree = await page.evaluate(
            """(maxNodes) => {
              const results = [];
              const walk = (el, depth) => {
                if (results.length >= maxNodes || depth > 10) return;
                const tag = el.tagName?.toLowerCase() || '';
                const role = el.getAttribute?.('role') || '';
                // Check if this is an interactive element (can be clicked/typed).
                const isInteractive = ['a','button','input','select','textarea'].includes(tag)
                  || ['button','link','textbox','combobox','checkbox','radio','tab','menuitem'].includes(role);
                // Check if this is a landmark element (organizes page structure).
                const isLandmark = ['main','nav','header','footer','aside','section','article','form'].includes(tag)
                  || ['navigation','main','banner','contentinfo','complementary','form','region'].includes(role);
                if (isInteractive || isLandmark) {
                  const rect = el.getBoundingClientRect?.() || {};
                  results.push({
                    tag, role,
                    // Get the most descriptive text available.
                    text: (el.innerText || el.value || el.getAttribute('aria-label') || el.getAttribute('placeholder') || '').slice(0, 100).trim(),
                    name: el.getAttribute('name') || '',
                    id: el.id || '',
                    type: el.getAttribute('type') || '',
                    href: el.getAttribute('href') || '',
                    disabled: el.disabled || false,
                    visible: rect.width > 0 && rect.height > 0,
                    depth,
                  });
                }
                // Recursively walk children.
                for (const child of el.children || []) walk(child, depth + 1);
              };
              walk(document.body, 0);
              return results;
            }""",
            max_nodes,
        )
        self.logger.tool_call("page_analyzer", "accessibility_tree", node_count=len(tree))
        return tree

    async def describe_for_llm(self, page: Page) -> str:
        """
        Return a compact text description of the page suitable for LLM context.

        This creates a human-readable summary that the LLM can use to
        understand what's on the page and decide what to do next.

        OUTPUT FORMAT:
            Page: Example Domain
            URL: https://example.com

            Interactive elements:
              #main: Welcome to Example Domain
              a[href="/about"]: About
              button[name="submit"]: Submit

        Args:
            page: The Playwright page to describe.

        Returns:
            A compact text description (max ~60 lines).
        """
        title = await page.title()
        url = page.url
        tree = await self.accessibility_tree(page, max_nodes=100)

        lines = [f"Page: {title}", f"URL: {url}", "", "Interactive elements:"]
        for node in tree:
            if not node.get("visible", True):
                continue
            tag = node.get("tag", "")
            text = node.get("text", "")
            role = node.get("role", "")
            nid = node.get("id", "")
            # Build a CSS selector for the element.
            selector = f"#{nid}" if nid else f"{tag}[name=\"{node.get('name')}\"]" if node.get("name") else tag
            label = f"[{role}] " if role else ""
            lines.append(f"  {label}{selector}: {text[:80]}")

        return "\n".join(lines[:60])

    async def detect_loading(self, page: Page) -> dict[str, Any]:
        """
        Check if the page is still loading (spinners, skeletons, progress bars).

        WHY DETECT LOADING?
            Many modern pages load content dynamically (SPA frameworks).
            The agent needs to know when the page is "ready" before
            interacting with it. Interacting with a loading page leads
            to stale element references and failed clicks.

        DETECTS:
            - Elements with class containing "spinner", "loading", "skeleton", "progress"
            - Elements with role="progressbar"
            - Elements with aria-busy="true"

        Args:
            page: The Playwright page to check.

        Returns:
            Dict with is_loading (bool), loading_indicators (count),
            and document_ready_state.
        """
        result = await page.evaluate(
            """() => {
              const spinners = document.querySelectorAll(
                '[class*="spinner" i], [class*="loading" i], [class*="skeleton" i], '
                + '[class*="progress" i], [role="progressbar"], [aria-busy="true"]'
              );
              const visible = Array.from(spinners).filter(el => {
                const rect = el.getBoundingClientRect();
                return rect.width > 0 && rect.height > 0;
              });
              return {
                is_loading: visible.length > 0,
                loading_indicators: visible.length,
                document_ready_state: document.readyState,
              };
            }"""
        )
        return result

    async def detect_forms(self, page: Page) -> list[dict[str, Any]]:
        """
        Detect all forms on the page with their action URLs and field counts.

        Also detects CAPTCHA presence (reCAPTCHA, hCAPTCHA, etc.).

        WHY DETECT CAPTCHAS?
            CAPTCHAs prevent automated form submission. The agent needs
            to know if a form has a CAPTCHA so it can:
            1. Warn the user before attempting to fill it.
            2. Skip forms that are impossible to complete automatically.

        Args:
            page: The Playwright page to scan.

        Returns:
            List of dicts with action, method, id, field_count,
            has_submit, and has_captcha.
        """
        forms = await page.evaluate(
            """() => Array.from(document.querySelectorAll('form')).map(f => ({
              action: f.action || '',
              method: (f.method || 'GET').toUpperCase(),
              id: f.id || '',
              field_count: f.querySelectorAll('input, textarea, select').length,
              has_submit: !!f.querySelector('[type="submit"], button'),
              has_captcha: !!f.querySelector('[class*="captcha" i], [class*="recaptcha" i], iframe[src*="recaptcha"]'),
            }))"""
        )
        return forms

    async def detect_tables(self, page: Page, *, limit: int = 5) -> list[dict[str, Any]]:
        """
        Extract table headers and row counts from the page.

        Args:
            page: The Playwright page to scan.
            limit: Maximum number of tables to extract.

        Returns:
            List of dicts with headers, row_count, id, and class.
        """
        tables = await page.evaluate(
            """(limit) => Array.from(document.querySelectorAll('table')).slice(0, limit).map(t => ({
              headers: Array.from(t.querySelectorAll('th')).map(th => th.innerText.trim()).filter(Boolean),
              row_count: t.querySelectorAll('tbody tr, tr').length,
              id: t.id || '',
              class: t.className || '',
            }))""",
            limit,
        )
        return tables

    async def snapshot_text(self, page: Page) -> str:
        """
        Get a text snapshot of the page for diffing.

        Truncated to 5000 chars to keep snapshots manageable.
        """
        text = await page.evaluate("() => document.body?.innerText?.slice(0, 5000) || ''")
        return text

    async def diff_from_last(self, page: Page) -> dict[str, Any]:
        """
        Compare current page text with the last snapshot to detect changes.

        WHY DIFF?
            After clicking a button or submitting a form, the page may
            change. Diffing detects what changed, helping the agent
            understand the effect of its actions.

        ALGORITHM:
            1. Get current page text.
            2. Hash both current and last snapshot (MD5 for speed).
            3. If hashes differ, compute added/removed lines.

        Args:
            page: The Playwright page to diff.

        Returns:
            Dict with changed (bool), added_lines, removed_lines,
            and sample changes.
        """
        current = await self.snapshot_text(page)
        current_hash = hashlib.md5(current.encode()).hexdigest()
        last_hash = hashlib.md5(self._last_snapshot.encode()).hexdigest() if self._last_snapshot else ""

        changed = current_hash != last_hash
        if changed and self._last_snapshot:
            old_lines = set(self._last_snapshot.split("\n"))
            new_lines = set(current.split("\n"))
            added = new_lines - old_lines
            removed = old_lines - new_lines
        else:
            added = set()
            removed = set()

        self._last_snapshot = current
        return {
            "changed": changed,
            "added_lines": len(added),
            "removed_lines": len(removed),
            "sample_added": list(added)[:5],
            "sample_removed": list(removed)[:5],
        }

    async def detect_iframes(self, page: Page) -> list[dict[str, Any]]:
        """
        Detect iframes on the page.

        WHY DETECT IFRAMES?
            Iframes often contain important content (payment forms, embedded
            videos, third-party widgets). The agent needs to know about
            them to interact with their content.

        Args:
            page: The Playwright page to scan.

        Returns:
            List of dicts with src, name, id, width, and height.
        """
        iframes = await page.evaluate(
            """() => Array.from(document.querySelectorAll('iframe')).map(f => ({
              src: f.src || '',
              name: f.name || '',
              id: f.id || '',
              width: f.width || '',
              height: f.height || '',
            }))"""
        )
        return iframes


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. The accessibility tree filters the DOM to interactive/landmark elements.
#   2. JavaScript evaluation runs IN the browser, giving full DOM access.
#   3. Loading detection prevents interacting with unfinished pages.
#   4. Page diffing detects the effects of agent actions.
#   5. Compact descriptions fit within the LLM's context window.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   The agentic loop calls browse tools â†’ browse tools use PageAnalyzer
#   â†’ PageAnalyzer returns structured data â†’ LLM reasons about it.
#   This is the "perception" pipeline that makes web pages understandable.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add visual element detection (images, videos, icons).
#   - Add form field type inference (email, phone, date).
#   - Add page complexity scoring (how many interactive elements).
#   - Consider using Chrome DevTools Protocol for richer data.
# =============================================================================

