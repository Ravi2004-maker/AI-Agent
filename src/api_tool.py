"""
=============================================================================
api_tool.py â€” HTTP API Request Tools for the Agentic Loop
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 2 API tools:

    1. api_request: Make HTTP requests (GET/POST/PUT/DELETE) with approval.
    2. api_request_get: Make GET requests without approval (read-only).

    These tools let the LLM interact with external APIs â€” REST endpoints,
    webhooks, microservices, etc.

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers each function.
    - httpx: Async HTTP client for making requests.
    - agentic_loop.py: LLM selects these tools for API interactions.

LEARNING NOTES:
    - json.loads(): Parses JSON string â†’ Python dict. If parsing fails,
      the body is sent as raw text (graceful fallback).
    - response.is_success: True if status code is 2xx.
    - json=parsed_body: httpx sends dict as JSON with Content-Type header.
    - content=parsed_body: httpx sends string as raw body.
    - Tool delegation: api_request_get calls api_request("GET", ...).
=============================================================================
"""



from __future__ import annotations

import json
from typing import Any

import httpx

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="api_request",
    description="Make an HTTP API request (GET/POST/PUT/DELETE) and return the response.",
    parameters=[
        ToolParameter(name="method", description="HTTP method.", type="string", choices=["GET", "POST", "PUT", "PATCH", "DELETE"]),
        ToolParameter(name="url", description="API endpoint URL.", type="string"),
        ToolParameter(name="headers", description="JSON string of headers.", type="string", required=False, default="{}"),
        ToolParameter(name="body", description="JSON string of request body.", type="string", required=False, default=""),
        ToolParameter(name="timeout", description="Timeout in seconds.", type="integer", required=False, default="30"),
    ],
    risk_level=RiskLevel.MEDIUM,
    requires_approval=True,
    category="api",
)
async def api_request(method: str, url: str, headers: str = "{}", body: str = "", timeout: int = 30, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Make an HTTP API request with flexible body handling.

    BODY HANDLING:
        - If body is valid JSON â†’ send as JSON (Content-Type: application/json).
        - If body is plain text â†’ send as raw content.
        - If body is empty â†’ send no body (for GET/DELETE).

    LEARNING NOTE:
        httpx has two parameters for request bodies:
        - json= : Serializes dict as JSON, sets Content-Type header.
        - content= : Sends raw bytes/string, no automatic Content-Type.
        We choose based on the parsed body type.
    """
    try:
        parsed_headers = json.loads(headers) if headers else {}
    except json.JSONDecodeError:
        parsed_headers = {}
    parsed_body = None
    if body:
        try:
            parsed_body = json.loads(body)
        except json.JSONDecodeError:
            parsed_body = body

    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
        response = await client.request(method.upper(), url, headers=parsed_headers, json=parsed_body if isinstance(parsed_body, dict) else None, content=parsed_body if isinstance(parsed_body, str) else None)
    # Try to parse response as JSON, fall back to raw text.
    try:
        resp_json = response.json()
        resp_text = json.dumps(resp_json, indent=2)[:5000]
    except Exception:
        resp_text = response.text[:5000]
    return {
        "success": response.is_success,
        "status_code": response.status_code,
        "headers": dict(response.headers),
        "body": resp_text,
    }


@register_tool(
    name="api_request_get",
    description="Make a GET request to an API endpoint. No approval needed for read-only.",
    parameters=[
        ToolParameter(name="url", description="API endpoint URL.", type="string"),
        ToolParameter(name="headers", description="JSON string of headers.", type="string", required=False, default="{}"),
    ],
    risk_level=RiskLevel.LOW,
    requires_approval=False,
    category="api",
)
async def api_request_get(url: str, headers: str = "{}", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Make a GET request without approval (read-only, safe).

    LEARNING NOTE:
        This is a thin wrapper around api_request() â€” it delegates
        to the full implementation with method="GET". This pattern
        avoids code duplication while providing a simpler interface
        for the common case.
    """
    return await api_request("GET", url, headers=headers, _context=_context)


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Two API tools: api_request (approval-gated) and api_request_get (safe).
#   2. Flexible body handling: JSON dict or raw text.
#   3. response.is_success for status code checking.
#   4. Tool delegation: api_request_get wraps api_request.
#   5. Truncation ([:5000]) prevents overwhelming the LLM context.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   agentic_loop â†’ LLM selects "api_request" â†’ approval gate â†’
#   httpx request â†’ response returned to LLM.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add authentication helpers (Bearer token, API key).
#   - Add response caching (for repeated GET requests).
#   - Add retry with exponential backoff.
#   - Add request/response logging for debugging.
# =============================================================================

