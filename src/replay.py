"""
=============================================================================
replay.py — Run Replay and Inspection
=============================================================================

ROLE IN THE SYSTEM:
    This module loads data from a completed run and presents it as a
    navigable timeline. It reads from the JSONL event logs, tool call
    records, error logs, artifacts, and screenshots produced during
    the run.

    DATA SOURCES (per run directory):
        - events.jsonl: All lifecycle and service events.
        - tool_calls.jsonl: Every tool invocation with args and results.
        - errors.log: Error-level events (JSONL format).
        - artifacts/*.json: Artifact manifests.
        - screenshots/*.png: Browser screenshots.

INTERACTIONS WITH OTHER MODULES:
    - storage.py: RunRepository provides run metadata (run_id, status, etc.).
    - config.py: AgentSettings provides base paths.
    - Rich: Panel and Table for formatted console output.
    - cli.py: The 'replay' command invokes RunReplay.print_timeline().

LEARNING NOTES:
    - JSONL (JSON Lines) is an append-only format — each line is a
      valid JSON object. This makes it crash-resilient: a partial write
      only corrupts one line, not the entire file.
    - json.JSONDecodeError is caught per-line: one malformed line doesn't
      prevent loading the rest of the log.
    - Rich Table provides formatted, color-coded console output.
=============================================================================
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import AgentSettings
from .storage import RunRepository


class RunReplay:
    """
    Replay and inspect a past agent run.

    USAGE:
        replay = RunReplay(settings, repository)
        replay.print_timeline("run_abc123")  # Pretty-print to console
        data = replay.timeline("run_abc123")  # Get raw data dict
    """

    def __init__(self, settings: AgentSettings, repository: RunRepository) -> None:
        self.settings = settings
        self.repository = repository
        self.console = Console()

    def get_run_dir(self, run_id: str) -> Path | None:
        """
        Get the directory path for a run from the database.

        Returns:
            Path to the run directory, or None if run not found.
        """
        run = self.repository.get_run(run_id)
        if not run:
            return None
        return Path(run["run_dir"])

    def load_events(self, run_id: str) -> list[dict[str, Any]]:
        """
        Load the full event stream for a run from events.jsonl.

        LEARNING NOTE:
            JSONL parsing is done line-by-line with error handling per line.
            This is intentional: if one line is corrupted (e.g., from a
            crash mid-write), the rest of the log is still usable.
        """
        run_dir = self.get_run_dir(run_id)
        if not run_dir:
            return []
        events_path = run_dir / "events.jsonl"
        if not events_path.exists():
            return []
        events: list[dict[str, Any]] = []
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    # Skip corrupted lines — don't let one bad line
                    # prevent loading the entire log.
                    continue
        return events

    def load_tool_calls(self, run_id: str) -> list[dict[str, Any]]:
        """
        Load tool call records for a run from tool_calls.jsonl.

        Each record contains: tool name, arguments, result, duration, status.
        """
        run_dir = self.get_run_dir(run_id)
        if not run_dir:
            return []
        tool_path = run_dir / "tool_calls.jsonl"
        if not tool_path.exists():
            return []
        calls: list[dict[str, Any]] = []
        for line in tool_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    calls.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return calls

    def load_errors(self, run_id: str) -> list[dict[str, Any]]:
        """
        Load error events for a run from errors.log.

        Despite the .log extension, this file uses JSONL format.
        """
        run_dir = self.get_run_dir(run_id)
        if not run_dir:
            return []
        errors_path = run_dir / "errors.log"
        if not errors_path.exists():
            return []
        errors: list[dict[str, Any]] = []
        for line in errors_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    errors.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return errors

    def list_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        """
        List artifact manifests produced during a run.

        Reads all .json files from the artifacts/ directory. Each file
        is a manifest written by ArtifactStore.register().
        """
        run_dir = self.get_run_dir(run_id)
        if not run_dir:
            return []
        artifacts_dir = run_dir / "artifacts"
        if not artifacts_dir.exists():
            return []
        artifacts: list[dict[str, Any]] = []
        for f in artifacts_dir.iterdir():
            if f.suffix == ".json":
                try:
                    artifacts.append(json.loads(f.read_text(encoding="utf-8")))
                except Exception:
                    # If a manifest is corrupted, include it with an error note
                    # rather than silently skipping it.
                    artifacts.append({"path": str(f), "error": "Could not parse."})
        return artifacts

    def list_screenshots(self, run_id: str) -> list[str]:
        """
        List screenshot file paths from a run.

        Returns sorted list of paths to image files (.png, .jpg, .jpeg, .webp).
        """
        run_dir = self.get_run_dir(run_id)
        if not run_dir:
            return []
        screenshots_dir = run_dir / "screenshots"
        if not screenshots_dir.exists():
            return []
        return sorted(str(p) for p in screenshots_dir.iterdir() if p.suffix in {".png", ".jpg", ".jpeg", ".webp"})

    def timeline(self, run_id: str) -> dict[str, Any]:
        """
        Build a complete timeline of a run for display or export.

        Aggregates all data sources into a single dict with counts
        and full data lists. This is the "data model" that print_timeline()
        renders to the console.

        Returns:
            Dict with run metadata, counts, and full event/tool/error/artifact lists.
        """
        run_data = self.repository.get_run(run_id)
        events = self.load_events(run_id)
        tool_calls = self.load_tool_calls(run_id)
        errors = self.load_errors(run_id)
        artifacts = self.list_artifacts(run_id)
        screenshots = self.list_screenshots(run_id)

        return {
            "run": run_data,
            "event_count": len(events),
            "tool_call_count": len(tool_calls),
            "error_count": len(errors),
            "artifact_count": len(artifacts),
            "screenshot_count": len(screenshots),
            "events": events,
            "tool_calls": tool_calls,
            "errors": errors,
            "artifacts": artifacts,
            "screenshots": screenshots,
        }

    def print_timeline(self, run_id: str) -> None:
        """
        Pretty-print the run timeline to the console using Rich.

        OUTPUT FORMAT:
            1. Header panel: Run ID, task kind, status, timestamps, counts.
            2. Events table: Time, level, type, message (up to 50 events).
            3. Errors list: Error events (up to 10).
            4. Screenshots list: File names (up to 10).

        LEARNING NOTE:
            Rich Table.add_row() accepts a 'style' parameter for row-level
            coloring. Error rows are red, warnings are yellow.
            The [:50] slice limits output to prevent overwhelming the console.
        """
        tl = self.timeline(run_id)
        run = tl.get("run") or {}

        # Header panel with run summary.
        self.console.print(Panel.fit(
            f"Run ID: {run.get('run_id', run_id)}\n"
            f"Task: {run.get('task_kind', '?')} | Status: {run.get('status', '?')}\n"
            f"Created: {run.get('created_at', '?')}\n"
            f"Events: {tl['event_count']} | Tools: {tl['tool_call_count']} | "
            f"Errors: {tl['error_count']} | Artifacts: {tl['artifact_count']} | "
            f"Screenshots: {tl['screenshot_count']}",
            title="Run Timeline",
        ))

        # Events table with color-coded severity levels.
        if tl["events"]:
            table = Table(title="Events")
            table.add_column("Time", width=12)
            table.add_column("Level", width=8)
            table.add_column("Type", width=30)
            table.add_column("Message")
            for ev in tl["events"][:50]:
                # Extract time portion (HH:MM:SS) from ISO timestamp.
                ts = ev.get("timestamp", "")
                if isinstance(ts, str) and len(ts) > 19:
                    ts = ts[11:19]
                level = ev.get("level", "info").upper()
                style = {"ERROR": "red", "WARNING": "yellow", "CRITICAL": "bold red"}.get(level, "")
                table.add_row(str(ts), level, ev.get("event_type", ""), ev.get("message", "")[:80], style=style)
            self.console.print(table)

        # Error summary.
        if tl["errors"]:
            self.console.print(f"\n[red]Errors ({tl['error_count']}):[/red]")
            for err in tl["errors"][:10]:
                self.console.print(f"  ✗ {err.get('event_type', '')}: {err.get('message', '')[:120]}")

        # Screenshot list.
        if tl["screenshots"]:
            self.console.print(f"\nScreenshots: {', '.join(Path(s).name for s in tl['screenshots'][:10])}")


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Replay loads data from 5 sources: events, tool_calls, errors, artifacts, screenshots.
#   2. JSONL parsing is per-line with error handling — one bad line doesn't break the rest.
#   3. Rich Panel + Table provides formatted, color-coded console output.
#   4. timeline() aggregates all data; print_timeline() renders it.
#   5. [:50] and [:10] slices prevent overwhelming console output.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   cli.py 'replay' command → RunReplay.print_timeline() → reads from
#   run directory files → displays formatted timeline.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add interactive mode (navigate between events with arrow keys).
#   - Add export to HTML report.
#   - Add diff between two runs.
#   - Add filtering by event type or severity.
# =============================================================================
