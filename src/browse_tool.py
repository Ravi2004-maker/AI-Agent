"""
=============================================================================
browse_tool.py â€” Browser Interaction Tools for the Agentic Loop
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 7 browser tools that let the LLM interact with
    web pages through Playwright:

    1. browse_navigate: Go to a URL, get page title and text.
    2. browse_click: Click elements by CSS selector or text.
    3. browse_type: Type text into input fields.
    4. browse_extract_text: Read text from specific elements.
    5. browse_screenshot: Capture page screenshots.
    6. browse_get_links: Extract all links from a page.
    7. browse_evaluate_js: Execute arbitrary JavaScript (HIGH risk).

    These tools are the "hands" of the browser agent â€” they translate
    the LLM's intentions into concrete browser actions.

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool adds each function to the global registry.
    - browser.py: BrowserManager and Page objects from _context.
    - agentic_loop.py: Calls these tools when the LLM selects them.
    - models.py: ToolParameter defines each tool's input schema.

LEARNING NOTES:
    - _context is a dict passed by the orchestrator containing all
      subsystems (browser_manager, browser_context, current_page, etc.).
    - Playwright's locator API: .first gets the first match, .count()
      checks existence before interaction to avoid exceptions.
    - risk_level controls whether approval is needed (HIGH = approval required).
=============================================================================
"""



from __future__ import annotations

from typing import Any

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="browse_navigate",
    description="Navigate the browser to a URL and return the page title and a text snapshot of visible content.",
    parameters=[
        ToolParameter(name="url", description="The URL to navigate to.", type="string"),
    ],
    risk_level=RiskLevel.LOW,
    category="browser",
)
async def browse_navigate(url: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Navigate to a URL and store the page in _context for subsequent tool calls.

    Enhanced with fallback navigation strategy if the primary load fails.
    """
    browser_mgr = _context["browser_manager"]
    browser_ctx = _context["browser_context"]
    try:
        page = await browser_mgr.new_page(browser_ctx, url)
    except Exception as first_err:
        # Fallback: try with less strict load strategy
        try:
            page = await browser_mgr.new_page(browser_ctx, url)
            await page.goto(url, wait_until="commit", timeout=15000)
        except Exception:
            return {"success": False, "error": f"Failed to navigate to {url}: {first_err}"}
    # Store page reference so other tools (click, type, etc.) can use it.
    _context["current_page"] = page
    title = await page.title()
    text = await page.evaluate("() => document.body?.innerText?.slice(0, 5000) || ''")
    return {"title": title, "url": page.url, "text_preview": text, "success": True}


@register_tool(
    name="browse_click",
    description="Click an element on the current page by CSS selector or visible text.",
    parameters=[
        ToolParameter(name="selector", description="CSS selector or text= selector for the element.", type="string"),
    ],
    risk_level=RiskLevel.LOW,
    requires_approval=False,
    category="browser",
)
async def browse_click(selector: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Click an element on the current page.

    SELECTOR FORMATS:
        - CSS: "button.submit", "#login", "a[href='/about']"
        - Text: "text=Sign In" (Playwright's text selector)

    SAFETY:
        Checks .count() before clicking to avoid Playwright errors
        when the element doesn't exist.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open. Use browse_navigate first."}
    locator = page.locator(selector).first
    count = await locator.count()
    if count == 0:
        return {
            "success": False,
            "error": f"No element matches selector: {selector}. "
                     f"Try using browse_get_page_structure to see available elements, "
                     f"or try a text= selector (e.g., text='Sign In').",
        }
    await locator.click()
    # Wait for any navigation triggered by the click.
    await page.wait_for_load_state("domcontentloaded", timeout=10_000)
    return {"success": True, "url_after": page.url, "title_after": await page.title()}


@register_tool(
    name="browse_type",
    description="Type text into an input/textarea on the current page.",
    parameters=[
        ToolParameter(name="selector", description="CSS selector for the input element.", type="string"),
        ToolParameter(name="text", description="The text to type.", type="string"),
    ],
    risk_level=RiskLevel.LOW,
    category="browser",
)
async def browse_type(selector: str, text: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Fill a text input or textarea on the current page.

    LEARNING NOTE:
        locator.fill() clears the field first, then types the text.
        This is different from locator.type() which types character by
        character (useful for triggering keypress events).
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}
    locator = page.locator(selector).first
    await locator.fill(text)
    return {"success": True, "selector": selector}


@register_tool(
    name="browse_extract_text",
    description="Extract visible text from the current page or a specific element.",
    parameters=[
        ToolParameter(name="selector", description="CSS selector. Use 'body' for full page.", type="string", required=False, default="body"),
    ],
    risk_level=RiskLevel.LOW,
    category="browser",
)
async def browse_extract_text(selector: str = "body", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Extract visible text from a specific element or the full page.

    TRUNCATION: Returns up to 5000 chars to prevent overwhelming the LLM
    context window. For larger content, the LLM can use browse_evaluate_js
    with a custom JavaScript expression.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}
    locator = page.locator(selector).first
    count = await locator.count()
    if count == 0:
        return {"success": False, "error": f"Element not found: {selector}"}
    text = await locator.inner_text()
    return {"success": True, "text": text[:5000]}


@register_tool(
    name="browse_screenshot",
    description="Take a screenshot of the current page and save it as an artifact.",
    parameters=[
        ToolParameter(name="full_page", description="Whether to capture the full scrollable page.", type="boolean", required=False, default="true"),
    ],
    risk_level=RiskLevel.LOW,
    category="browser",
)
async def browse_screenshot(full_page: bool = True, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Capture a screenshot of the current page.

    LEARNING NOTE:
        full_page=True captures the entire scrollable page (not just the
        viewport). This is useful for documentation but produces larger files.
        Screenshots are saved to the run's screenshots_dir for later review.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}
    from pathlib import Path
    from ..utils import new_id
    screenshots_dir = Path(_context["run_context"].screenshots_dir)
    filename = f"screenshot-{new_id('shot')}.png"
    path = screenshots_dir / filename
    await page.screenshot(path=str(path), full_page=full_page)
    return {"success": True, "path": str(path)}


@register_tool(
    name="browse_get_links",
    description="Extract all links (href) from the current page.",
    parameters=[],
    risk_level=RiskLevel.LOW,
    category="browser",
)
async def browse_get_links(*, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Extract all HTTP links from the current page using JavaScript.

    LEARNING NOTE:
        The JavaScript runs in the browser context (not Python).
        It filters for http links only (excludes javascript:, mailto:, etc.)
        and limits to 50 links to prevent overwhelming output.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}
    links = await page.evaluate(
        """() => Array.from(document.querySelectorAll('a[href]'))
              .map(a => ({text: a.innerText.trim().slice(0, 100), href: a.href}))
              .filter(l => l.href.startsWith('http'))
              .slice(0, 50)"""
    )
    return {"success": True, "links": links, "count": len(links)}


@register_tool(
    name="browse_evaluate_js",
    description="Execute JavaScript on the current page and return the result. Use with caution.",
    parameters=[
        ToolParameter(name="expression", description="JavaScript expression to evaluate.", type="string"),
    ],
    risk_level=RiskLevel.HIGH,
    requires_approval=True,
    category="browser",
)
async def browse_evaluate_js(expression: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Execute arbitrary JavaScript on the current page.

    WHY HIGH RISK?
        JavaScript evaluation can: modify page content, steal data,
        trigger network requests, access cookies, etc. This is the
        most powerful browser tool â€” use with extreme caution.

    APPROVAL: Requires user approval before execution.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}
    try:
        result = await page.evaluate(expression)
        return {"success": True, "result": str(result)[:3000]}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Seven browser tools: navigate, click, type, extract_text, screenshot, get_links, evaluate_js.
#   2. _context dict carries subsystems (browser_manager, current_page, run_context).
#   3. Playwright locator API: .first, .count(), .click(), .fill(), .inner_text().
#   4. Risk levels: most tools are LOW risk, only evaluate_js is HIGH.
#   5. Truncation ([:5000], [:3000]) prevents overwhelming the LLM context.
#
# HOW IT FITS THE BIGPER SYSTEM:
#   agentic_loop â†’ LLM selects "browse_navigate" â†’ registry.get("browse_navigate")
#   â†’ browse_navigate(url, _context=ctx) â†’ returns result to LLM.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add browse_wait_for_selector (wait for dynamic content).
#   - Add browse_scroll (scroll down for lazy-loaded content).
#   - Add browse_back/forward (navigation history).
#   - Add element highlighting before interaction (for debugging).
# =============================================================================

