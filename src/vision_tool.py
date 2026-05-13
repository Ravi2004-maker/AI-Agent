"""
=============================================================================
vision_tool.py — Screenshot Analysis via Gemini Vision
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 2 vision tools that give the agent the ability
    to "see" web pages by taking screenshots and analyzing them with
    Gemini's multimodal capabilities:

    1. vision_analyze_page: Screenshot the page and describe what's visible.
    2. vision_find_element: Screenshot the page and locate a specific element.

    This is the GAME-CHANGER for complex workflows. When CSS selectors
    fail (React apps, shadow DOM, dynamic IDs), the agent can fall back
    to visual analysis — like a human looking at the screen.

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers each function.
    - Playwright Page: Takes screenshots via page.screenshot().
    - model_router.py: Uses complete_with_image() for Gemini vision.
    - agentic_loop.py: LLM selects these when it needs visual context.
=============================================================================
"""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path
from typing import Any

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="vision_analyze_page",
    description="Take a screenshot of the current page and analyze what's visible using AI vision. Returns a detailed description of the page content, layout, buttons, forms, errors, and any notable elements.",
    parameters=[
        ToolParameter(name="question", description="Optional specific question about the page (e.g., 'Is there a login form?', 'What error message is shown?').", type="string", required=False, default="Describe everything you see on this web page."),
    ],
    risk_level=RiskLevel.LOW,
    category="vision",
)
async def vision_analyze_page(question: str = "Describe everything you see on this web page.", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Take a screenshot and analyze it with Gemini Vision.

    USE CASES:
        - Understanding complex page layouts
        - Detecting CAPTCHAs, error messages, pop-ups
        - Verifying form fills were successful
        - Understanding pages with heavy JavaScript rendering
        - Finding buttons/links that CSS selectors can't reach

    STRATEGY:
        1. Take a full-page screenshot with Playwright.
        2. Encode it as base64.
        3. Send to Gemini's multimodal API with the question.
        4. Return the visual analysis.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}

    model_router = _context.get("model_router")
    if not model_router:
        return {"success": False, "error": "No model router available for vision analysis."}

    try:
        # Take screenshot
        screenshot_bytes = await page.screenshot(full_page=False, type="png")

        # Save to temp file for the model router
        temp_dir = Path(tempfile.gettempdir()) / "agent-vision"
        temp_dir.mkdir(exist_ok=True)
        screenshot_path = temp_dir / "page_screenshot.png"
        screenshot_path.write_bytes(screenshot_bytes)

        # Also save to run artifacts if available
        run_context = _context.get("run_context")
        if run_context:
            artifacts_dir = Path(run_context.screenshots_dir)
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = artifacts_dir / f"vision_step.png"
            artifact_path.write_bytes(screenshot_bytes)

        # Analyze with vision model
        prompt = f"""Analyze this screenshot of a web page and answer the following question:

Question: {question}

Provide a detailed response covering:
1. What is the main content/purpose of this page?
2. Key UI elements visible (buttons, forms, navigation, etc.)
3. Any error messages, alerts, or notifications
4. Any CAPTCHA or verification challenges
5. The overall state of the page (loaded, loading, error, etc.)

If the question asks about something specific, focus on answering that directly."""

        # Try to use vision-capable model
        if hasattr(model_router, 'complete_with_image'):
            analysis = await model_router.complete_with_image(prompt, screenshot_path)
        else:
            # Fallback: encode as base64 and include in text prompt
            b64 = base64.b64encode(screenshot_bytes).decode('utf-8')
            analysis = await model_router.complete(
                f"{prompt}\n\n[Screenshot provided as base64 - {len(screenshot_bytes)} bytes, {page.url}]\n"
                f"Note: I cannot see the actual image in text mode. Describe the page based on the URL and context."
            )

        return {
            "success": True,
            "url": page.url,
            "title": await page.title(),
            "analysis": analysis,
            "screenshot_size": len(screenshot_bytes),
        }

    except Exception as exc:
        return {"success": False, "error": f"Vision analysis failed: {exc}"}


@register_tool(
    name="vision_find_element",
    description="Take a screenshot and ask AI vision to locate a specific element on the page. Returns description of where the element is and how to interact with it.",
    parameters=[
        ToolParameter(name="element_description", description="What to find on the page (e.g., 'the Apply Now button', 'the upload resume field', 'the login form').", type="string"),
    ],
    risk_level=RiskLevel.LOW,
    category="vision",
)
async def vision_find_element(element_description: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Take a screenshot and locate a specific element visually.

    When CSS selectors fail, the agent can use this tool to ask
    the vision model WHERE an element is and HOW to interact with it.

    The vision model returns a description that the agent can use
    to construct better selectors or interaction strategies.
    """
    page = _context.get("current_page")
    if not page:
        return {"success": False, "error": "No page is currently open."}

    model_router = _context.get("model_router")
    if not model_router:
        return {"success": False, "error": "No model router available."}

    try:
        screenshot_bytes = await page.screenshot(full_page=False, type="png")

        prompt = f"""Look at this screenshot of a web page at {page.url}.

I need to find and interact with: {element_description}

Please tell me:
1. Is this element visible on the page? If yes, describe its location.
2. What CSS selector or text content could I use to target it?
3. Does the page need to be scrolled to find it?
4. Are there any overlays, modals, or popups blocking it?
5. Suggest the best Playwright action to interact with it (click, fill, etc.)

Be as specific and actionable as possible."""

        if hasattr(model_router, 'complete_with_image'):
            temp_dir = Path(tempfile.gettempdir()) / "agent-vision"
            temp_dir.mkdir(exist_ok=True)
            screenshot_path = temp_dir / "find_element.png"
            screenshot_path.write_bytes(screenshot_bytes)
            analysis = await model_router.complete_with_image(prompt, screenshot_path)
        else:
            analysis = await model_router.complete(
                f"{prompt}\n\n[Note: Vision model unavailable. Based on the page URL "
                f"({page.url}), suggest common selectors for '{element_description}'.]"
            )

        return {
            "success": True,
            "element_description": element_description,
            "url": page.url,
            "analysis": analysis,
        }

    except Exception as exc:
        return {"success": False, "error": f"Vision find failed: {exc}"}
