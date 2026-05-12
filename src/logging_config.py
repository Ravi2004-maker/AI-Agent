"""
=============================================================================
logging_config.py â€” Structured Python Logging Configuration
=============================================================================

ROLE IN THE SYSTEM:
    This module configures Python's built-in `logging` module for the
    entire agent system. It provides two output formats:
    1. JSON: Structured, machine-readable logs for files (for log
       aggregation tools like ELK, Splunk, CloudWatch).
    2. Pretty: Colored, human-readable logs for the console (for
       developers watching the agent run).

    It also sets up log rotation to prevent log files from growing
    unbounded during long-running daemon processes.

INTERACTIONS WITH OTHER MODULES:
    - runtime.py: Calls setup_logging() at startup.
    - run_logger.py: Uses Python logging as a secondary output.
    - All modules: Use get_logger("module_name") to get loggers.

LEARNING NOTES:
    - Python's logging module uses a hierarchical namespace: "agent",
      "agent.run", "agent.browser", etc. Child loggers inherit settings
      from parents unless overridden.
    - Log rotation (RotatingFileHandler) prevents disk exhaustion by
      capping file size and keeping a fixed number of backups.
    - Two formatters (JSON + Pretty) serve different audiences: machines
      and humans. Production systems typically use JSON for everything.
=============================================================================
"""



from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any


class JSONFormatter(logging.Formatter):
    """
    Emit log records as single-line JSON objects (JSONL format).

    WHY JSON LOGS?
        Machine-readable logs enable:
        - Automated parsing and alerting
        - Full-text search in log aggregation tools
        - Structured queries (e.g., "all ERROR logs from module X")
        - Correlation across distributed systems

    OUTPUT FORMAT:
        {"timestamp": "2024-01-15T10:30:00Z", "level": "INFO",
         "logger": "agent.run", "message": "Task started",
         "module": "orchestrator", "function": "execute",
         "line": 42}
    """

    def format(self, record: logging.LogRecord) -> str:
        """
        Convert a LogRecord to a JSON string.

        Args:
            record: The log record to format.

        Returns:
            A single-line JSON string.
        """
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        # Include exception info if present (for tracebacks).
        if record.exc_info and record.exc_info[1]:
            payload["exception"] = {
                "type": type(record.exc_info[1]).__name__,
                "message": str(record.exc_info[1]),
            }
        # Include extra data if attached (custom field from RunLogger).
        if hasattr(record, "extra_data"):
            payload["data"] = record.extra_data
        # default=str handles non-serializable types (datetime, Path, etc.)
        return json.dumps(payload, default=str)


class PrettyFormatter(logging.Formatter):
    """
    Colored console output for human readability.

    Uses ANSI escape codes for color:
    - Cyan for DEBUG
    - Green for INFO
    - Yellow for WARNING
    - Red for ERROR
    - Bold red for CRITICAL

    OUTPUT FORMAT:
        [10:30:00] INFO     agent.run: Task started

    NOTE: ANSI codes may not render correctly in all terminals
    (e.g., Windows CMD without ANSI support). The Rich console
    in run_logger.py handles this better.
    """

    # ANSI escape codes for terminal colors.
    # \033[Xm sets the text attribute; \033[0m resets.
    COLORS = {
        "DEBUG": "\033[36m",     # cyan
        "INFO": "\033[32m",      # green
        "WARNING": "\033[33m",   # yellow
        "ERROR": "\033[31m",     # red
        "CRITICAL": "\033[1;31m",  # bold red
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        """
        Format a log record with color and timestamp.

        Args:
            record: The log record to format.

        Returns:
            A colored string like "[10:30:00] INFO     agent.run: Message"
        """
        color = self.COLORS.get(record.levelname, "")
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        return f"{color}[{ts}] {record.levelname:<8}{self.RESET} {record.name}: {record.getMessage()}"


def setup_logging(
    *,
    level: str = "INFO",
    log_dir: Path | None = None,
    json_file: bool = True,
    console: bool = True,
    max_bytes: int = 10 * 1024 * 1024,  # 10 MB
    backup_count: int = 5,
) -> logging.Logger:
    """
    Configure the root agent logger with console and/or file handlers.

    This is called once at startup (by runtime.py). It clears any
    existing handlers and sets up fresh ones.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
               Controls which messages are emitted.
        log_dir: Directory for log files. If None, file logging is disabled.
        json_file: Whether to write structured JSON logs to a file.
        console: Whether to show pretty-printed logs in the terminal.
        max_bytes: Max size per log file before rotation (default 10 MB).
        backup_count: Number of rotated log files to keep (default 5).

    Returns:
        The configured root logger for the 'agent' namespace.

    LOG ROTATION:
        RotatingFileHandler keeps the log file from growing forever:
        - When agent.log reaches 10 MB, it's renamed to agent.log.1.
        - agent.log.1 becomes agent.log.2, etc.
        - Only 5 backups are kept (agent.log.1 through agent.log.5).
        - Oldest backups are deleted.
        Total disk usage: ~60 MB max (current + 5 Ã— 10 MB).

    WHY CLEAR HANDLERS?
        setup_logging() may be called multiple times (e.g., in tests).
        Clearing prevents duplicate log output from accumulated handlers.
    """
    root_logger = logging.getLogger("agent")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    root_logger.handlers.clear()

    if console:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setFormatter(PrettyFormatter())
        console_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        root_logger.addHandler(console_handler)

    if json_file and log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "agent.log",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(JSONFormatter())
        # File logs capture everything (DEBUG+) regardless of console level.
        # This ensures detailed logs are always available for debugging.
        file_handler.setLevel(logging.DEBUG)
        root_logger.addHandler(file_handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a child logger under the 'agent' namespace.

    USAGE:
        logger = get_logger("browser")
        logger.info("Browser started")  # Logs as "agent.browser"

    WHY CHILD LOGGERS?
        The hierarchical namespace lets you:
        1. Filter logs by module (e.g., "show only agent.browser.*").
        2. Set per-module log levels (e.g., DEBUG for agent.browser).
        3. Identify the source of each log message.

    Args:
        name: The child logger name (e.g., "browser", "orchestrator").

    Returns:
        A Logger instance under the "agent.{name}" namespace.
    """
    return logging.getLogger(f"agent.{name}")


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Two formatters serve two audiences: JSON for machines, Pretty for humans.
#   2. Log rotation prevents disk exhaustion in long-running processes.
#   3. Hierarchical logger namespaces enable fine-grained filtering.
#   4. File logs capture DEBUG+ (everything), console shows INFO+ (configurable).
#   5. `default=str` in JSON serialization handles non-serializable types.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   runtime.py calls setup_logging() once at startup. All other modules
#   get loggers via get_logger(). The RunLogger (run_logger.py) bridges
#   between the custom JSONL event system and Python's logging module.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add structured context (run_id, step_name) to all log records.
#   - Consider structlog for more ergonomic structured logging.
#   - Add log shipping to external services (CloudWatch, Datadog).
#   - Add log sampling for high-volume DEBUG logs in production.
# =============================================================================

