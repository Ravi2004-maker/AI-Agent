"""
=============================================================================
form_tool.py â€” Form Automation Tools for the Agentic Loop
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 3 form tools:

    1. form_analyze: Detect form fields, types, labels, and CAPTCHAs.
    2. form_fill_field: Fill a single form field by type.
    3. form_submit: Find and click the submit button.

    These tools enable the LLM to interact with web forms â€” a critical
    capability for automation tasks like job applications, sign-ups, etc.

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers each function.
    - Playwright Page: All tools operate on _context["current_page"].
    - agentic_loop.py: LLM selects these tools for form-filling tasks.

LEARNING NOTES:
    - JavaScript evaluation in form_analyze: Generates CSS selectors
      programmatically (more reliable than manual selectors).
    - offsetParent !== null: Filters out hidden elements (display:none).
    - CAPTCHA detection: Checks for common CAPTCHA selectors before filling.
    - Multiple submit button selectors: Different sites use different patterns.
=============================================================================
"""



from __future__ import annotations

from typing import Any

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="form_analyze",
    description="Analyze the form fields on the current page, returning selectors, types, labels, and options.",
    parameters=[],
    risk_level=RiskLevel.LOW,
    category="form",
)
async def form_analyze(*, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Analyze all visible form fields on the current page.

    JAVASCRIPT EXPLAINED:
        The JS code does 3 things:
        1. cssPath(): Generates a unique CSS selector for each element.
           Uses id if available, otherwise builds a path using :nth-child().
        2. labelFor(): Finds the label for each field via multiple strategies:
           aria-label â†’ <label> element â†’ closest <label> â†’ placeholder â†’ name.
        3. Main: Selects all input/textarea/select elements, filters hidden
           ones (offsetParent !== null), and extracts metadata.

    CAPTCHA DETECTION:
        Checks for elements with "captcha" or "recaptcha" in class/id attributes.
        If detected, the LLM should warn the user before attempting to fill.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}
    fields = await page.evaluate(
        """
        () => {
          function cssPath(el) {
            if (el.id) return `#${CSS.escape(el.id)}`;
            const segs = [];
            let cur = el;
            while (cur && cur.nodeType === Node.ELEMENT_NODE && cur !== document.body) {
              let sel = cur.tagName.toLowerCase();
              if (cur.getAttribute('name')) {
                sel += `[name="${cur.getAttribute('name')}"]`;
                segs.unshift(sel);
                break;
              }
              const sibs = Array.from(cur.parentElement ? cur.parentElement.children : []);
              sel += `:nth-child(${sibs.indexOf(cur) + 1})`;
              segs.unshift(sel);
              cur = cur.parentElement;
            }
            return segs.join(' > ');
          }
          function labelFor(el) {
            const aria = el.getAttribute('aria-label');
            if (aria) return aria;
            if (el.labels && el.labels.length > 0) return Array.from(el.labels).map(l => l.innerText.trim()).join(' ');
            const closest = el.closest('label');
            if (closest) return closest.innerText.trim();
            return el.getAttribute('placeholder') || el.getAttribute('name') || '';
          }
          return Array.from(document.querySelectorAll('input, textarea, select'))
            .filter(n => n.offsetParent !== null)
            .map(n => ({
              selector: cssPath(n),
              tag: n.tagName.toLowerCase(),
              type: (n.getAttribute('type') || n.tagName.toLowerCase()).toLowerCase(),
              name: n.getAttribute('name') || '',
              label: labelFor(n),
              required: n.required || n.getAttribute('aria-required') === 'true',
              options: n.tagName.toLowerCase() === 'select'
                ? Array.from(n.querySelectorAll('option')).map(o => o.value || o.innerText.trim()).filter(Boolean)
                : [],
            }));
        }
        """
    )
    captcha_detected = await page.evaluate(
        """() => !!(
            document.querySelector('[class*="captcha" i], [id*="captcha" i], [class*="recaptcha" i], iframe[src*="recaptcha"]')
        )"""
    )
    return {"success": True, "fields": fields, "field_count": len(fields), "captcha_detected": captcha_detected}


@register_tool(
    name="form_fill_field",
    description="Fill a single form field on the current page.",
    parameters=[
        ToolParameter(name="selector", description="CSS selector for the field.", type="string"),
        ToolParameter(name="value", description="Value to enter.", type="string"),
        ToolParameter(name="field_type", description="Field type: text, email, select, checkbox, radio, textarea, etc.", type="string", required=False, default="text"),
    ],
    risk_level=RiskLevel.LOW,
    category="form",
)
async def form_fill_field(selector: str, value: str, field_type: str = "text", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Fill a single form field based on its type.

    TYPE-SPECIFIC HANDLING:
        - text/email/tel/url/password/number/search/date/textarea: locator.fill()
        - select: locator.select_option()
        - checkbox: locator.check() or locator.uncheck() based on value.
        - radio: locator.check()

    LEARNING NOTE:
        locator.fill() clears the field first, then types the value.
        locator.select_option() selects a dropdown option by value or label.
        locator.check()/uncheck() handles checkbox state.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}
    locator = page.locator(selector).first
    try:
        if field_type in {"text", "email", "tel", "url", "password", "number", "search", "date", "textarea"}:
            await locator.fill(str(value))
        elif field_type == "select":
            await locator.select_option(str(value))
        elif field_type == "checkbox":
            if str(value).lower() in {"true", "1", "yes"}:
                await locator.check()
            else:
                await locator.uncheck()
        elif field_type == "radio":
            await locator.check()
        else:
            await locator.fill(str(value))
        return {"success": True, "selector": selector, "value": value}
    except Exception as exc:
        return {"success": False, "error": str(exc), "selector": selector}


@register_tool(
    name="form_submit",
    description="Submit the form on the current page by clicking the submit button.",
    parameters=[
        ToolParameter(name="selector", description="Optional CSS selector for the submit button.", type="string", required=False, default=""),
    ],
    risk_level=RiskLevel.HIGH,
    requires_approval=True,
    category="form",
)
async def form_submit(selector: str = "", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Find and click the submit button on the current page.

    FALLBACK STRATEGY:
        If no selector is provided, tries multiple common patterns:
        1. button[type="submit"]
        2. input[type="submit"]
        3. div[role="button"]
        4. text=Submit, text=Send, text=Next

    WHY HIGH RISK + APPROVAL?
        Form submission may trigger irreversible actions (purchases,
        account creation, data sending). The approval gate ensures
        the user confirms before the action is taken.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}
    candidates = [selector] if selector else [
        'button[type="submit"]',
        'input[type="submit"]',
        'div[role="button"]',
        'text=Submit',
        'text=Send',
        'text=Next',
    ]
    for sel in candidates:
        if not sel:
            continue
        try:
            loc = page.locator(sel).first
            if await loc.count() > 0:
                await loc.click()
                await page.wait_for_load_state("networkidle", timeout=10_000)
                return {"success": True, "url_after": page.url, "title_after": await page.title()}
        except Exception:
            continue
    return {"success": False, "error": "Could not find a submit button on the page."}


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Three form tools: analyze, fill_field, submit.
#   2. JavaScript-based field analysis generates CSS selectors programmatically.
#   3. CAPTCHA detection warns the LLM before attempting to fill.
#   4. Type-specific field handling (text, select, checkbox, radio).
#   5. Multiple fallback selectors for submit buttons.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   agentic_loop â†’ LLM selects "form_analyze" â†’ detects fields â†’
#   LLM selects "form_fill_field" for each field â†’
#   LLM selects "form_submit" â†’ approval gate â†’ submission.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add form validation checking before submission.
#   - Add file upload support.
#   - Add multi-step form handling (wizard flows).
#   - Add smart field detection (auto-detect field types).
# =============================================================================

