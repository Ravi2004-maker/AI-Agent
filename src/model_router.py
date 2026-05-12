"""
=============================================================================
model_router.py — LLM Provider Routing with Failover and Circuit Breakers
=============================================================================

ROLE IN THE SYSTEM:
    This module handles ALL communication with LLM providers. It
    implements a multi-layer resilience strategy:

    1. MULTI-KEY: Multiple API keys per provider for rate limit resilience.
    2. MULTI-MODEL: Multiple model variants (for Gemini) to handle 404s.
    3. FAILOVER: OpenRouter (primary) → Gemini (fallback).
    4. CIRCUIT BREAKER: Each provider has its own circuit breaker to
       fail fast when a provider is down.
    5. RESPONSE VALIDATION: Checks for empty responses.

    The `plan_task()` method also provides LLM-based task classification
    with heuristic fallback.

INTERACTIONS WITH OTHER MODULES:
    - runtime.py: Creates the ModelRouter with settings.
    - agentic_loop.py: Calls complete() for each ReAct iteration.
    - planner.py: Calls plan_task() for task classification.
    - tools/llm_tool.py: Calls complete() for sub-queries.
    - error_handling.py: Uses CircuitBreaker per provider.

LEARNING NOTES:
    - Multi-key rotation handles API rate limits (429 errors).
    - Circuit breakers prevent cascading failures.
    - The failover chain (OpenRouter → Gemini) ensures high availability.
    - Response validation catches empty/malformed LLM responses.
=============================================================================
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_fixed

from .config import AgentSettings
from .error_handling import CircuitBreaker, CircuitOpenError


# =========================================================================
# Fallback Configuration
# =========================================================================
# Model variants for Gemini provider failover.
_GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-flash-lite",
]

# SECURITY: API keys are loaded ONLY from environment variables (via .env).
# Never hardcode keys in source code. Configure via:
#   OPENROUTER_API_KEY=sk-or-v1-...
#   GEMINI_API_KEY=AIza...
# Multiple keys for failover can be comma-separated in a future version.
_OPENROUTER_KEYS: list[str] = []
_GEMINI_KEYS: list[str] = []


class ModelRouter:
    """
    Routes LLM calls across providers with failover and circuit breakers.

    USAGE:
        router = ModelRouter(settings)
        response = await router.complete("What is the capital of France?")
        classification = await router.plan_task("Download videos from YouTube")

    FAILOVER CHAIN:
        1. Try OpenRouter (all keys, configured model)
        2. If all OpenRouter keys fail → try Gemini (all keys, all models)
        3. If all Gemini keys fail → raise RuntimeError

    CIRCUIT BREAKER:
        Each provider has a CircuitBreaker that "opens" after 5 consecutive
        failures and stays open for 60 seconds. This prevents wasting time
        on a provider that's clearly down.
    """

    def __init__(self, settings: AgentSettings):
        """
        Initialize the router with API keys and circuit breakers.

        Args:
            settings: AgentSettings with API keys and model configuration.
        """
        self.settings = settings

        # Each provider gets its own circuit breaker.
        self._openrouter_circuit = CircuitBreaker(failure_threshold=5, recovery_timeout=60.0)
        self._gemini_circuit = CircuitBreaker(failure_threshold=5, recovery_timeout=60.0)

        # Build key lists: primary key from settings first, then fallbacks.
        # This ensures the user's configured key is tried first.
        self._or_keys: list[str] = []
        if settings.openrouter_api_key:
            self._or_keys.append(settings.openrouter_api_key)
        for k in _OPENROUTER_KEYS:
            if k not in self._or_keys:
                self._or_keys.append(k)

        self._gemini_keys: list[str] = []
        if settings.gemini_api_key:
            self._gemini_keys.append(settings.gemini_api_key)
        for k in _GEMINI_KEYS:
            if k not in self._gemini_keys:
                self._gemini_keys.append(k)

    def _validate_response(self, text: str) -> str:
        """
        Validate that the LLM returned a non-empty response.

        Args:
            text: The response text to validate.

        Returns:
            The stripped text.

        Raises:
            ValueError: If the response is empty or whitespace.
        """
        if not text or not text.strip():
            raise ValueError("Model returned an empty response.")
        return text.strip()

    async def _openrouter_completion(self, prompt: str) -> str:
        """
        Call OpenRouter with automatic key rotation.

        KEY ROTATION:
            If one key fails (rate limit, auth error), the next key is
            tried. This handles 429 (rate limit) and 401 (invalid key)
            errors gracefully.

        Args:
            prompt: The prompt to send to the LLM.

        Returns:
            The LLM's response text.

        Raises:
            CircuitOpenError: If the circuit breaker is open.
            RuntimeError: If all keys fail.
        """
        if not self._or_keys:
            raise RuntimeError("No OpenRouter API keys configured.")

        # Check circuit breaker before attempting any calls.
        self._openrouter_circuit.ensure_closed()

        last_error: Exception | None = None
        for key in self._or_keys:
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.settings.openrouter_model,
                "messages": [{"role": "user", "content": prompt}],
            }
            try:
                async with httpx.AsyncClient(timeout=90) as client:
                    response = await client.post(
                        f"{self.settings.openrouter_base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    response.raise_for_status()
                    data = response.json()
                text = data["choices"][0]["message"]["content"]
                # Success — reset the circuit breaker.
                self._openrouter_circuit.record_success()
                return self._validate_response(text)
            except Exception as exc:
                last_error = exc
                continue  # Try next key.
        # All keys failed — record failure (may trip the circuit breaker).
        self._openrouter_circuit.record_failure(last_error)
        raise last_error or RuntimeError("All OpenRouter keys exhausted.")

    async def _gemini_completion(self, prompt: str) -> str:
        """
        Call Google Gemini with automatic key and model rotation.

        MULTI-KEY × MULTI-MODEL:
            This tries every combination of key × model. If a model
            returns 404 (not found), it skips to the next model.
            If a key is rate-limited (429), it skips to the next key.
            If a key has a connection error, it skips to the next key.

        Args:
            prompt: The prompt to send to the LLM.

        Returns:
            The LLM's response text.

        Raises:
            CircuitOpenError: If the circuit breaker is open.
            RuntimeError: If all key/model combinations fail.
        """
        if not self._gemini_keys:
            raise RuntimeError("No Gemini API keys configured.")

        self._gemini_circuit.ensure_closed()

        last_error: Exception | None = None
        # Try the configured model first, then fallback models.
        models_to_try = [self.settings.gemini_model] + [m for m in _GEMINI_MODELS if m != self.settings.gemini_model]

        # Try each key with each model
        for key in self._gemini_keys:
            for model in models_to_try:
                params = {"key": key}
                payload = {
                    "contents": [{"parts": [{"text": prompt}]}]
                }
                try:
                    async with httpx.AsyncClient(timeout=90) as client:
                        response = await client.post(
                            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                            params=params,
                            json=payload,
                        )
                        response.raise_for_status()
                        data = response.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    self._gemini_circuit.record_success()
                    return self._validate_response(text)
                except httpx.HTTPStatusError as exc:
                    last_error = exc
                    if exc.response.status_code == 429:
                        # Rate limited — try next model with a brief delay.
                        await asyncio.sleep(0.5)
                        continue
                    elif exc.response.status_code == 404:
                        # Model not found — try next model.
                        continue
                    else:
                        # Other HTTP error — try next key.
                        break
                except Exception as exc:
                    last_error = exc
                    break  # Connection error — try next key.
            else:
                continue  # If inner loop didn't break, continue to next key.

            # If we hit a 429 or other error that broke the inner loop, continue to next key
            await asyncio.sleep(1.0)

        self._gemini_circuit.record_failure(last_error)
        raise last_error or RuntimeError("All Gemini keys/models exhausted.")

    async def complete(self, prompt: str) -> str:
        """
        Try OpenRouter first (all keys), fall back to Gemini (all keys).

        This is the main entry point for LLM calls. It implements the
        full failover chain with circuit breakers.

        Args:
            prompt: The prompt to send to the LLM.

        Returns:
            The LLM's response text.

        Raises:
            RuntimeError: If all providers fail.

        FAILOVER CHAIN:
            OpenRouter (all keys) → Gemini (all keys × all models) → Error
        """
        errors: list[str] = []
        if self._or_keys:
            try:
                return await self._openrouter_completion(prompt)
            except CircuitOpenError as exc:
                errors.append(f"OpenRouter circuit open: {exc}")
            except Exception as exc:
                errors.append(f"OpenRouter failed: {exc}")
        if self._gemini_keys:
            try:
                return await self._gemini_completion(prompt)
            except CircuitOpenError as exc:
                errors.append(f"Gemini circuit open: {exc}")
            except Exception as exc:
                errors.append(f"Gemini failed: {exc}")
        raise RuntimeError(f"All model providers failed: {'; '.join(errors) or 'No API keys configured.'}")

    async def complete_with_image(self, prompt: str, image_path: Path) -> str:
        """
        Send a prompt with an image to Gemini's multimodal API.

        This enables VISION capabilities — the agent can "see" screenshots
        and analyze visual content. Uses Gemini's native multimodal support.

        Args:
            prompt: The text prompt/question about the image.
            image_path: Path to the image file (PNG, JPEG, etc.).

        Returns:
            The model's text analysis of the image.

        Falls back to text-only completion if vision call fails.
        """
        if not self._gemini_keys:
            # Fallback to text-only
            return await self.complete(prompt + "\n\n[Note: Vision model unavailable, responding based on text context only.]")

        import base64

        # Read and encode the image
        image_bytes = image_path.read_bytes()
        b64_image = base64.b64encode(image_bytes).decode("utf-8")

        # Determine MIME type
        suffix = image_path.suffix.lower()
        mime_types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}
        mime_type = mime_types.get(suffix, "image/png")

        # Vision-capable Gemini models
        vision_models = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"]

        last_error: Exception | None = None
        for key in self._gemini_keys:
            for model in vision_models:
                payload = {
                    "contents": [{
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": mime_type, "data": b64_image}},
                        ]
                    }]
                }
                try:
                    async with httpx.AsyncClient(timeout=120) as client:
                        response = await client.post(
                            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                            params={"key": key},
                            json=payload,
                        )
                        response.raise_for_status()
                        data = response.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return self._validate_response(text)
                except httpx.HTTPStatusError as exc:
                    last_error = exc
                    if exc.response.status_code in (404, 429):
                        await asyncio.sleep(0.5)
                        continue
                    break
                except Exception as exc:
                    last_error = exc
                    break

        # Fallback to text-only if all vision attempts fail
        try:
            return await self.complete(prompt + "\n\n[Vision model failed, responding based on text context only.]")
        except Exception:
            raise last_error or RuntimeError("Vision and text completion both failed.")

    async def plan_task(self, prompt: str) -> dict[str, Any]:
        """
        Classify task kind using LLM, with heuristic fallback.

        The LLM is asked to classify the task into one of the predefined
        categories and return a JSON object with "kind" and "rationale".

        FALLBACK STRATEGY:
            1. Try LLM classification.
            2. If LLM fails, use keyword-based heuristic routing.

        Args:
            prompt: The task description to classify.

        Returns:
            A dict with "kind" (str) and "rationale" (str), or "raw" if
            the LLM response couldn't be parsed.
        """
        try:
            response = await self.complete(
                "Classify the following task into exactly one of these categories: "
                "form_automation, video_download, scraping, api_request, code_execution, "
                "email, data_transform, file_management, general.\n"
                "Return ONLY a JSON object with keys 'kind' and 'rationale'. No markdown fences.\n\n"
                f"Task: {prompt}"
            )
            # Try to parse JSON from response
            text = response.strip()
            # Strip markdown fences if present.
            if text.startswith("```"):
                lines = text.split("\n")
                text = "\n".join(lines[1:])
                if text.rstrip().endswith("```"):
                    text = text.rstrip()[:-3]
            try:
                parsed = json.loads(text)
                if "kind" in parsed:
                    return parsed
            except json.JSONDecodeError:
                # Try regex to find JSON object in the text.
                import re
                match = re.search(r'\{[^}]+\}', text)
                if match:
                    try:
                        parsed = json.loads(match.group(0))
                        if "kind" in parsed:
                            return parsed
                    except json.JSONDecodeError:
                        pass
            return {"raw": response}
        except Exception:
            # Fallback to heuristic routing if LLM is unavailable.
            return self._heuristic_route(prompt)

    def _heuristic_route(self, prompt: str) -> dict[str, Any]:
        """
        Keyword-based task classification (no LLM required).

        This is the "last resort" fallback when the LLM is unavailable.
        It uses simple keyword matching to classify tasks.

        ALGORITHM:
            For each (keywords, kind) pair:
                If any keyword appears in the prompt → return that kind.
            Default: "general" (use the agentic loop).

        Args:
            prompt: The task description to classify.

        Returns:
            A dict with "kind" and "rationale".
        """
        lowered = prompt.lower()
        routes = [
            (["video", "download", "mp4", "media"], "video_download"),
            (["form", "fill", "submit", "input"], "form_automation"),
            (["api", "request", "endpoint", "rest"], "api_request"),
            (["email", "mail", "send", "smtp"], "email"),
            (["code", "script", "python", "execute", "program"], "code_execution"),
            (["csv", "data", "transform", "aggregate", "filter"], "data_transform"),
            (["file", "folder", "directory", "read", "write", "list"], "file_management"),
            (["scrape", "extract", "crawl", "parse", "website"], "scraping"),
        ]
        for keywords, kind in routes:
            if any(kw in lowered for kw in keywords):
                return {"kind": kind, "rationale": f"Heuristic route based on keywords: {keywords}"}
        return {"kind": "general", "rationale": "Default route - will use agentic loop."}


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Multi-key rotation handles API rate limits (429 errors) gracefully.
#   2. Circuit breakers prevent cascading failures by failing fast.
#   3. The failover chain (OpenRouter → Gemini) ensures high availability.
#   4. Multi-model rotation (for Gemini) handles model-specific errors (404).
#   5. Heuristic fallback ensures task classification works even when LLMs
#      are unavailable.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   This is the ONLY module that talks to LLM APIs. The agentic loop
#   and planner call complete() and plan_task() through this router.
#   The circuit breakers and key rotation are transparent to callers.
#
# IMPROVEMENT SUGGESTIONS:
#   - Move API keys to a secrets manager (Vault, AWS Secrets Manager).
#   - Add token counting and cost tracking per call.
#   - Add response caching for identical prompts.
#   - Consider streaming responses for long completions.
#   - Add latency-based routing (prefer the faster provider).
#   - Add jitter to the sleep calls to prevent thundering herd.
# =============================================================================
