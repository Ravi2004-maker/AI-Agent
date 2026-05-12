"""
=============================================================================
daemon_service.py — Background Daemon for Queue-Based Task Processing
=============================================================================

ROLE IN THE SYSTEM:
    This module runs the agent as a long-lived background process that
    polls a queue directory for task files. External systems (scripts,
    cron jobs, webhooks) can submit tasks by writing JSON files to the
    queue directory — no API server needed.

    QUEUE PROTOCOL:
        1. External system writes a JSON file to queue_dir/task_name.json
        2. Daemon detects the file, renames it to .processing (atomic claim).
        3. Daemon parses and executes the task via the orchestrator.
        4. .processing file is deleted after execution (success or failure).
        5. Heartbeat is written to status.json every poll cycle.

    STOPPING THE DAEMON:
        Write any file named "stop.signal" to daemon_dir. The daemon
        will complete the current task, then exit gracefully.

INTERACTIONS WITH OTHER MODULES:
    - config.py: AgentSettings provides daemon_dir and queue_dir paths.
    - runtime.py: AgentRuntime wires all subsystems together.
    - orchestrator.py: AgentOrchestrator dispatches tasks to services.
    - utils.py: write_json for status file.

LEARNING NOTES:
    - File-based queuing is simple and requires no message broker (Redis, etc.).
    - Atomic rename (.json → .processing) prevents two daemons from picking
      up the same task (works on most filesystems).
    - asyncio.sleep(2) is the poll interval — trades latency for CPU usage.
    - PID in status.json enables external monitoring (check if process alive).
=============================================================================
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from .config import AgentSettings, ensure_agent_home
from .models import FormInputMode, OutputFormat, TaskKind, TaskRequest
from .orchestrator import AgentOrchestrator
from .runtime import AgentRuntime
from .utils import write_json


def _status_payload(pid: int, state: str) -> dict[str, str | int]:
    """
    Build the status.json payload with process info and heartbeat.

    Args:
        pid: The daemon's process ID (for monitoring).
        state: Current state ("running", "stopped").

    Returns:
        Dict with pid, state, and ISO timestamp.
    """
    return {
        "pid": pid,
        "state": state,
        "heartbeat": datetime.now(UTC).isoformat(),
    }


def parse_task_request(payload: dict) -> TaskRequest:
    """
    Parse a JSON task file into a TaskRequest object.

    MAPPING:
        - kind → TaskKind enum (e.g., "scraping" → TaskKind.SCRAPING)
        - mode → FormInputMode enum (e.g., "synthetic" → FormInputMode.SYNTHETIC)
        - output_format → OutputFormat enum
        - All other fields are passed through directly.

    Args:
        payload: The parsed JSON dict from the task file.

    Returns:
        A validated TaskRequest object.

    LEARNING NOTE:
        Pydantic validates all fields at construction time. If the JSON
        contains invalid values (e.g., kind="invalid"), this raises
        ValidationError immediately — before the task reaches the orchestrator.
    """
    kind = payload.get("kind", "general")
    return TaskRequest(
        kind=TaskKind(kind),
        prompt=payload.get("prompt"),
        url=payload.get("url"),
        count=payload.get("count", 1),
        mode=FormInputMode(payload.get("mode", "synthetic")),
        output_dir=payload.get("output_dir"),
        output_format=OutputFormat(payload.get("output_format", "json")),
        limit=payload.get("limit", 10),
        max_pages=payload.get("max_pages", 1),
        seed_urls=payload.get("seed_urls", []),
        metadata=payload.get("metadata", {}),
    )


async def run_daemon() -> None:
    """
    Main daemon loop — polls queue_dir for task files and executes them.

    LOOP:
        1. Write heartbeat to status.json (includes PID for monitoring).
        2. Check for stop.signal — if present, clean up and exit.
        3. Iterate over *.json files in queue_dir (sorted for determinism).
        4. Atomically claim each file by renaming to .processing.
        5. Parse and execute the task via the orchestrator.
        6. Delete .processing file in 'finally' (always, even on error).
        7. Sleep 2 seconds, then repeat.

    ATOMIC CLAIM (step 4):
        rename() is atomic on most filesystems. This prevents two daemon
        instances from processing the same task file. If two daemons race,
        one gets the file and the other gets FileNotFoundError.

    STOP SIGNAL:
        Write any file named "stop.signal" to daemon_dir. The daemon
        checks for it at the start of each poll cycle, so the worst case
        latency is one poll interval (2 seconds).
    """
    settings = AgentSettings()
    ensure_agent_home(settings)
    status_path = settings.daemon_dir / "status.json"
    stop_path = settings.daemon_dir / "stop.signal"
    # Wire up all subsystems (config → storage → logger → orchestrator).
    runtime = AgentRuntime(settings)
    orchestrator = AgentOrchestrator(runtime)
    while True:
        # Heartbeat: external monitoring can check if daemon is alive.
        write_json(status_path, _status_payload(os.getpid(), "running"))
        # Graceful shutdown: stop.signal triggers clean exit.
        if stop_path.exists():
            stop_path.unlink(missing_ok=True)
            write_json(status_path, _status_payload(os.getpid(), "stopped"))
            return
        # Process all pending task files (sorted for deterministic order).
        for task_file in sorted(settings.queue_dir.glob("*.json")):
            # Atomic claim: rename prevents double-processing by concurrent daemons.
            processing_file = task_file.with_suffix(".processing")
            task_file.replace(processing_file)
            payload = json.loads(processing_file.read_text(encoding="utf-8"))
            try:
                await orchestrator.execute(parse_task_request(payload))
            finally:
                # Always clean up the .processing file, even if execution failed.
                processing_file.unlink(missing_ok=True)
        # Poll interval: 2 seconds balances latency vs CPU usage.
        await asyncio.sleep(2)


# Entry point: run the daemon with 'python -m src.agent.daemon_service'
if __name__ == "__main__":
    asyncio.run(run_daemon())


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. File-based queuing requires no external message broker.
#   2. Atomic rename (.json → .processing) prevents double-processing.
#   3. Stop signal file enables graceful shutdown without kill signals.
#   4. Heartbeat in status.json enables external health monitoring.
#   5. Polling with asyncio.sleep(2) balances latency vs CPU.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   External scripts write JSON task files → daemon_service picks them up →
#   orchestrator.execute() dispatches to the appropriate service →
#   results are written to the run directory.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add watchdog (inotify/FSEvents) instead of polling for instant response.
#   - Add task priority (sort by priority field, not just filename).
#   - Add max concurrent tasks (currently sequential).
#   - Add retry of failed tasks (currently just deletes the .processing file).
#   - Add task timeout (kill long-running tasks after N minutes).
# =============================================================================
