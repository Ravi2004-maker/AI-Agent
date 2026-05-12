"""
=============================================================================
run_logger.py — Per-Run Event and Tool Call Logger
=============================================================================

ROLE IN THE SYSTEM:
    This module provides RunLogger, the structured logging system for
    individual task runs. It writes four types of output:
    1. Events JSONL: Every significant event (tool calls, approvals, errors).
    2. Tool calls JSONL: Detailed tool invocation records.
    3. Stdout JSONL: Human-readable console output (for replay).
    4. Errors JSONL: Filtered error events only (for quick triage).

    It also bridges to Python's logging module and prints to the console
    via Rich for real-time monitoring.

INTERACTIONS WITH OTHER MODULES:
    - runtime.py: Creates RunLogger instances via build_logger().
    - orchestrator.py: Uses the logger for lifecycle events.
    - agentic_loop.py: Uses the logger for step-by-step recording.
    - tools/*: Use the logger for tool-level events.
    - replay.py: Reads the JSONL files produced by this logger.

LEARNING NOTES:
    - This logger uses JSONL (JSON Lines) format for crash resilience.
    - Four separate output streams allow targeted analysis:
      - events.jsonl: full picture
      - tool_calls.jsonl: tool performance analysis
      - stdout.jsonl: replay the run visually
      - errors.jsonl: quick error triage
    - The Rich console provides real-time colored output during execution.
=============================================================================
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from rich.console import Console

from .models import EventLevel, ToolEvent
from .utils import append_jsonl


# Mapping from our EventLevel enum to Python's logging levels.
# This bridges the custom event system with Python's standard logging.
_LEVEL_MAP = {
    EventLevel.DEBUG: logging.DEBUG,
    EventLevel.INFO: logging.INFO,
    EventLevel.WARNING: logging.WARNING,
    EventLevel.ERROR: logging.ERROR,
    EventLevel.CRITICAL: logging.CRITICAL,
}


class RunLogger:
    """
    Structured logger for a single task run.

    Writes to four JSONL files simultaneously:
    - events_path: All events (the complete audit trail)
    - tool_calls_path: Tool-specific records (for tool analysis)
    - stdout_path: Human-readable output (for replay)
    - errors_path: Error events only (for quick triage)

    USAGE:
        logger = RunLogger(events_path, tool_calls_path, stdout_path, errors_path)
        logger.event("task_started", "Processing task", task_id="run_abc")
        logger.tool_call("browse_navigate", "started", url="https://example.com")
        logger.error("tool_failed", "Navigation failed", error="timeout")

    DESIGN:
        Each event is written to MULTIPLE destinations:
        1. events.jsonl (structured, for analysis)
        2. Console via Rich (real-time monitoring)
        3. stdout.jsonl (for replay)
        4. errors.jsonl (if error/critical)
        5. Python logging module (for log aggregation)

        This "fan-out" pattern ensures no information is lost regardless
        of which output you're looking at.
    """

    def __init__(self, events_path: Path, tool_calls_path: Path, stdout_path: Path, errors_path: Path):
        """
        Initialize the logger with four output paths.

        Args:
            events_path: Path for the events JSONL file.
            tool_calls_path: Path for the tool calls JSONL file.
            stdout_path: Path for the stdout JSONL file.
            errors_path: Path for the errors JSONL file.
        """
        self.events_path = events_path
        self.tool_calls_path = tool_calls_path
        self.stdout_path = stdout_path
        self.errors_path = errors_path
        self.console = Console()
        self._python_logger = logging.getLogger("agent.run")
        self._event_count = 0

    @property
    def event_count(self) -> int:
        """Total number of events logged in this run."""
        return self._event_count

    def event(self, event_type: str, message: str, *, level: EventLevel = EventLevel.INFO, **details: Any) -> None:
        """
        Log a structured event — the primary logging method.

        This writes to ALL output destinations simultaneously.

        Args:
            event_type: Machine-readable event name (e.g., "task_started").
            message: Human-readable description.
            level: Severity level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
            **details: Arbitrary key-value data for structured logging.
        """
        self._event_count += 1

        # Create a structured event object.
        event = ToolEvent(level=level, event_type=event_type, message=message, details=details)
        # Write to events JSONL (the complete audit trail).
        append_jsonl(self.events_path, event.model_dump(mode="json"))

        # Build a human-readable console line.
        line = f"[{level.value.upper()}] {event_type}: {message}"
        if details:
            # Truncate long values for console readability.
            compact = {k: str(v)[:100] for k, v in details.items()}
            line += f" | {compact}"

        # Print to console via Rich (with ANSI colors).
        try:
            self.console.print(line)
        except UnicodeEncodeError:
            # Fallback for terminals that don't support Unicode.
            print(line.encode("ascii", errors="replace").decode("ascii"))
        # Also write to stdout JSONL (for replay).
        append_jsonl(self.stdout_path, {"line": line, "details": details})

        # Write errors to a separate file for quick triage.
        if level in (EventLevel.ERROR, EventLevel.CRITICAL):
            append_jsonl(self.errors_path, event.model_dump(mode="json"))

        # Bridge to Python's logging module (for log aggregation).
        py_level = _LEVEL_MAP.get(level, logging.INFO)
        self._python_logger.log(py_level, "%s: %s", event_type, message, extra={"extra_data": details})

    def tool_call(self, tool_name: str, action: str, **details: Any) -> None:
        """
        Log a tool call event (for tool performance analysis).

        Args:
            tool_name: Name of the tool being called.
            action: What's happening ("started", "completed", "failed").
            **details: Additional context (arguments, results, errors).
        """
        append_jsonl(
            self.tool_calls_path,
            {
                "tool_name": tool_name,
                "action": action,
                "details": details,
            },
        )
        self._python_logger.debug("tool_call: %s.%s", tool_name, action)

    def debug(self, event_type: str, message: str, **details: Any) -> None:
        """Log a DEBUG-level event (verbose, for development)."""
        self.event(event_type, message, level=EventLevel.DEBUG, **details)

    def warning(self, event_type: str, message: str, **details: Any) -> None:
        """Log a WARNING-level event (something unexpected but not fatal)."""
        self.event(event_type, message, level=EventLevel.WARNING, **details)

    def error(self, event_type: str, message: str, **details: Any) -> None:
        """Log an ERROR-level event (a failure that may affect the run)."""
        self.event(event_type, message, level=EventLevel.ERROR, **details)

    def critical(self, event_type: str, message: str, **details: Any) -> None:
        """Log a CRITICAL-level event (system-threatening failure)."""
        self.event(event_type, message, level=EventLevel.CRITICAL, **details)


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Four output streams (events, tool calls, stdout, errors) serve
#      different analysis needs.
#   2. JSONL format is crash-resilient — each line is independently parseable.
#   3. The "fan-out" pattern ensures no information is lost.
#   4. Rich console provides real-time colored monitoring.
#   5. Bridging to Python logging enables log aggregation integration.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   runtime.py creates a RunLogger per run. The orchestrator and agentic
#   loop use it to record everything. The replay module reads the JSONL
#   files to reconstruct past runs as navigable timelines.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add async writing (currently synchronous, which could slow down
#     high-frequency logging).
#   - Add log sampling for high-volume events.
#   - Consider circular buffer for stdout (replay only needs recent).
#   - Add log compression for archived runs.
# =============================================================================
