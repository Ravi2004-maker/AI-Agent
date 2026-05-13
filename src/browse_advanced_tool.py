"""
=============================================================================
browse_advanced_tool.py — Advanced Browser Interaction Tools
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 6 advanced browser tools that extend the agent's
    ability to interact with modern websites:

    1. browse_scroll: Scroll the page up/down to load lazy content.
    2. browse_wait_for: Wait for specific elements to appear (SPAs).
    3. browse_select_option: Select dropdown options by visible text.
    4. browse_upload_file: Upload files to file input fields.
    5. browse_get_page_structure: Get structured summary of page layout.
    6. browse_press_key: Press keyboard keys for form navigation.

    These tools are CRITICAL for complex workflows like job applications,
    where forms are multi-step, dynamically loaded, and require file uploads.

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers each function.
    - Playwright Page: All tools operate on _context["current_page"].
    - agentic_loop.py: LLM selects these tools for complex interactions.
=============================================================================
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="browse_scroll",
    description="Scroll the current page up or down by a specified amount. Use to load lazy-loaded content or reach elements below the fold.",
    parameters=[
        ToolParameter(name="direction", description="Scroll direction: 'down' or 'up'.", type="string"),
        ToolParameter(name="amount", description="Number of pixels to scroll (default 500). Use 'max' to scroll to bottom/top.", type="string", required=False, default="500"),
    ],
    risk_level=RiskLevel.LOW,
    category="browse",
)
async def browse_scroll(direction: str = "down", amount: str = "500", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Scroll the page to reveal lazy-loaded content or reach off-screen elements.

    WHY THIS IS CRITICAL:
        Modern websites use infinite scroll, lazy loading, and virtual
        lists. Without scrolling, the agent can only see the first
        viewport of content.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}

    try:
        if amount.lower() == "max":
            if direction == "down":
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            else:
                await page.evaluate("window.scrollTo(0, 0)")
        else:
            pixels = int(amount)
            delta = pixels if direction == "down" else -pixels
            await page.evaluate(f"window.scrollBy(0, {delta})")

        # Wait for any lazy-loaded content to appear
        await asyncio.sleep(1.0)

        # Report scroll position
        scroll_info = await page.evaluate("""
            () => ({
                scrollY: window.scrollY,
                scrollHeight: document.body.scrollHeight,
                viewportHeight: window.innerHeight,
                atBottom: (window.scrollY + window.innerHeight) >= (document.body.scrollHeight - 50),
                atTop: window.scrollY <= 10,
            })
        """)
        return {"success": True, "direction": direction, "scroll_info": scroll_info}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


@register_tool(
    name="browse_wait_for",
    description="Wait for a specific element to appear on the page. Use after navigating to dynamic pages or clicking buttons that load new content.",
    parameters=[
        ToolParameter(name="selector", description="CSS selector to wait for.", type="string"),
        ToolParameter(name="timeout", description="Max seconds to wait (default 10).", type="integer", required=False, default="10"),
        ToolParameter(name="state", description="Wait until element is 'visible', 'attached', or 'hidden'.", type="string", required=False, default="visible"),
    ],
    risk_level=RiskLevel.LOW,
    category="browse",
)
async def browse_wait_for(selector: str, timeout: int = 10, state: str = "visible", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Wait for a specific element to appear or disappear.

    WHY THIS IS CRITICAL:
        Single-page applications (SPAs) load content dynamically.
        The agent must wait for elements to appear before interacting
        with them. Without this, form_fill and click operations fail
        on dynamic pages.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}

    try:
        locator = page.locator(selector)
        await locator.wait_for(state=state, timeout=timeout * 1000)
        count = await locator.count()
        text = await locator.first.text_content() if count > 0 else ""
        return {
            "success": True,
            "selector": selector,
            "state": state,
            "found": count > 0,
            "count": count,
            "text": (text or "")[:200],
        }
    except Exception as exc:
        return {"success": False, "error": f"Wait timed out or failed: {exc}", "selector": selector}


@register_tool(
    name="browse_select_option",
    description="Select an option from a dropdown by its visible text or value. More reliable than form_fill_field for <select> elements.",
    parameters=[
        ToolParameter(name="selector", description="CSS selector for the <select> element.", type="string"),
        ToolParameter(name="option_text", description="The visible text of the option to select.", type="string"),
    ],
    risk_level=RiskLevel.LOW,
    category="browse",
)
async def browse_select_option(selector: str, option_text: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Select a dropdown option by visible text.

    Tries multiple strategies:
    1. select_option(label=...) — matches visible text
    2. select_option(value=...) — matches the value attribute
    3. JavaScript fallback — set value directly
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}

    try:
        # Try label match first (most user-friendly)
        try:
            await page.locator(selector).first.select_option(label=option_text, timeout=5000)
            return {"success": True, "selector": selector, "selected": option_text, "method": "label"}
        except Exception:
            pass

        # Try value match
        try:
            await page.locator(selector).first.select_option(value=option_text, timeout=5000)
            return {"success": True, "selector": selector, "selected": option_text, "method": "value"}
        except Exception:
            pass

        # JavaScript fallback: find option by text content
        result = await page.evaluate(f"""
            (text) => {{
                const select = document.querySelector('{selector}');
                if (!select) return {{ found: false }};
                const options = Array.from(select.options);
                const match = options.find(o =>
                    o.textContent.trim().toLowerCase().includes(text.toLowerCase())
                );
                if (match) {{
                    select.value = match.value;
                    select.dispatchEvent(new Event('change', {{ bubbles: true }}));
                    return {{ found: true, value: match.value, text: match.textContent.trim() }};
                }}
                return {{ found: false, available: options.map(o => o.textContent.trim()).slice(0, 20) }};
            }}
        """, option_text)

        if result.get("found"):
            return {"success": True, "selector": selector, "selected": result.get("text"), "method": "js_fallback"}
        else:
            return {"success": False, "error": f"Option '{option_text}' not found.", "available_options": result.get("available", [])}

    except Exception as exc:
        return {"success": False, "error": str(exc)}


@register_tool(
    name="browse_upload_file",
    description="Upload a file to a file input element on the page. Essential for resume uploads, document submissions, etc.",
    parameters=[
        ToolParameter(name="selector", description="CSS selector for the file input element (type='file').", type="string"),
        ToolParameter(name="file_path", description="Absolute path to the file to upload.", type="string"),
    ],
    risk_level=RiskLevel.HIGH,
    requires_approval=True,
    category="browse",
)
async def browse_upload_file(selector: str, file_path: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Upload a file to a file input element.

    WHY HIGH RISK:
        File uploads expose local files to websites. The approval gate
        ensures the user confirms which file is being shared.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}

    path = Path(file_path)
    if not path.exists():
        return {"success": False, "error": f"File not found: {file_path}"}

    try:
        locator = page.locator(selector).first
        await locator.set_input_files(str(path))
        return {
            "success": True,
            "selector": selector,
            "file": path.name,
            "size_bytes": path.stat().st_size,
        }
    except Exception as exc:
        return {"success": False, "error": str(exc)}


@register_tool(
    name="browse_get_page_structure",
    description="Get a structured summary of the current page: headings, forms, buttons, links, and key text. Use this to understand page layout before interacting.",
    parameters=[
        ToolParameter(name="include_links", description="Whether to include all links (default false to reduce noise).", type="boolean", required=False, default="false"),
    ],
    risk_level=RiskLevel.LOW,
    category="browse",
)
async def browse_get_page_structure(include_links: bool = False, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Extract a structured summary of the page layout.

    Returns:
        - Page title and URL
        - All headings (h1-h6) with text
        - All forms with their fields
        - All visible buttons
        - Key text content (first 2000 chars)
        - Optionally, all links

    WHY THIS IS CRITICAL:
        The LLM needs to understand the page structure before deciding
        what to click, fill, or interact with. Raw HTML is too noisy;
        this gives a clean, structured view.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}

    try:
        structure = await page.evaluate("""
            (includeLinks) => {
                const result = {
                    title: document.title,
                    url: window.location.href,
                    headings: [],
                    forms: [],
                    buttons: [],
                    links: [],
                    text_preview: '',
                };

                // Headings
                document.querySelectorAll('h1, h2, h3, h4, h5, h6').forEach(h => {
                    const text = h.textContent.trim();
                    if (text) result.headings.push({ tag: h.tagName.toLowerCase(), text: text.substring(0, 150) });
                });

                // Forms
                document.querySelectorAll('form').forEach((form, i) => {
                    const fields = [];
                    form.querySelectorAll('input, textarea, select').forEach(el => {
                        if (el.offsetParent !== null) {
                            fields.push({
                                tag: el.tagName.toLowerCase(),
                                type: el.getAttribute('type') || el.tagName.toLowerCase(),
                                name: el.getAttribute('name') || '',
                                placeholder: el.getAttribute('placeholder') || '',
                                required: el.required,
                            });
                        }
                    });
                    result.forms.push({
                        index: i,
                        action: form.getAttribute('action') || '',
                        method: form.getAttribute('method') || 'get',
                        fields: fields,
                    });
                });

                // Buttons
                document.querySelectorAll('button, input[type="submit"], a[role="button"], [role="button"]').forEach(btn => {
                    const text = btn.textContent.trim();
                    if (text && btn.offsetParent !== null) {
                        result.buttons.push({ text: text.substring(0, 100), tag: btn.tagName.toLowerCase() });
                    }
                });

                // Links (optional)
                if (includeLinks) {
                    document.querySelectorAll('a[href]').forEach(a => {
                        const text = a.textContent.trim();
                        const href = a.getAttribute('href');
                        if (text && href && !href.startsWith('#') && !href.startsWith('javascript:')) {
                            result.links.push({ text: text.substring(0, 100), href: href.substring(0, 200) });
                        }
                    });
                    result.links = result.links.slice(0, 50);
                }

                // Text preview
                const clone = document.body.cloneNode(true);
                clone.querySelectorAll('script, style, nav, footer, header, svg').forEach(el => el.remove());
                result.text_preview = clone.textContent.replace(/\\s+/g, ' ').trim().substring(0, 2000);

                return result;
            }
        """, include_links)

        return {
            "success": True,
            "page": structure,
            "summary": f"Page '{structure['title']}' has {len(structure['headings'])} headings, "
                       f"{len(structure['forms'])} forms, {len(structure['buttons'])} buttons.",
        }
    except Exception as exc:
        return {"success": False, "error": str(exc)}


@register_tool(
    name="browse_press_key",
    description="Press a keyboard key on the current page. Use for Enter, Tab, Escape, ArrowDown, etc.",
    parameters=[
        ToolParameter(name="key", description="Key to press: Enter, Tab, Escape, ArrowDown, ArrowUp, Space, Backspace, etc.", type="string"),
        ToolParameter(name="selector", description="Optional CSS selector to focus before pressing key.", type="string", required=False, default=""),
    ],
    risk_level=RiskLevel.LOW,
    category="browse",
)
async def browse_press_key(key: str, selector: str = "", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Press a keyboard key, optionally on a specific element.

    WHY THIS IS NEEDED:
        Many web interactions require keyboard input:
        - Enter to submit forms
        - Tab to move between fields
        - Escape to close modals
        - ArrowDown to navigate dropdowns
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}

    try:
        if selector:
            locator = page.locator(selector).first
            await locator.press(key)
        else:
            await page.keyboard.press(key)
        return {"success": True, "key": key, "selector": selector or "(page)"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
