"""
=============================================================================
metrics.py â€” Per-Run and Per-Tool Metrics Collection
=============================================================================

ROLE IN THE SYSTEM:
    This module tracks quantitative performance metrics for every run:
    - Duration, step count, LLM call count and latency
    - Per-tool success rates, average duration, error breakdown
    - Approval statistics (requested, granted, rejected)
    - Aggregate dashboard across all historical runs

    Metrics are the "feedback loop" for improvement â€” they tell you
    which tools are slow, which fail often, and how the agent performs
    over time.

INTERACTIONS WITH OTHER MODULES:
    - orchestrator.py: start_run() at beginning, finish_run() at end.
    - agentic_loop.py: record_step(), record_llm_call(), record_tool_call().
    - approval.py: record_approval() for each approval decision.
    - cli.py: export_dashboard() for the `metrics dashboard` command.
    - replay.py: Reads per-run metrics files.

LEARNING NOTES:
    - time.monotonic() is used instead of time.time() because monotonic
      clocks are immune to system clock changes (NTP adjustments, etc.).
    - Metrics are saved as per-run JSON files AND a rolling history.
    - The dashboard aggregates across the last 100 runs.
=============================================================================
"""



from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .utils import write_json


@dataclass
class ToolMetric:
    """
    Accumulated metrics for a single tool across one run.

    Tracks call count, success/failure rates, duration, and error types.
    Each tool gets its own ToolMetric instance within a run.

    USAGE:
        metric = ToolMetric(name="browse_navigate")
        metric.record(success=True, duration_ms=250.0)
        metric.record(success=False, duration_ms=5000.0, error_type="TimeoutError")
        print(metric.success_rate)  # 0.5
    """

    name: str
    call_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    total_duration_ms: float = 0.0
    # Tracks which exception types occurred and how many times.
    # Useful for identifying systemic issues (e.g., "80% of failures
    # are TimeoutError" â†’ increase timeout).
    error_types: dict[str, int] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        """Success rate as a float 0.0-1.0. Returns 0.0 if no calls."""
        # max(call_count, 1) prevents division by zero.
        return self.success_count / max(self.call_count, 1)

    @property
    def avg_duration_ms(self) -> float:
        """Average call duration in milliseconds. Returns 0.0 if no calls."""
        return self.total_duration_ms / max(self.call_count, 1)

    def record(self, success: bool, duration_ms: float, error_type: str | None = None) -> None:
        """
        Record the outcome of a single tool call.

        Args:
            success: Whether the call succeeded.
            duration_ms: How long the call took in milliseconds.
            error_type: Exception class name if failed (e.g., "TimeoutError").
        """
        self.call_count += 1
        self.total_duration_ms += duration_ms
        if success:
            self.success_count += 1
        else:
            self.failure_count += 1
            if error_type:
                self.error_types[error_type] = self.error_types.get(error_type, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dict for JSON persistence."""
        return {
            "name": self.name,
            "call_count": self.call_count,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "success_rate": round(self.success_rate, 3),
            "avg_duration_ms": round(self.avg_duration_ms, 1),
            "total_duration_ms": round(self.total_duration_ms, 1),
            "error_types": self.error_types,
        }


@dataclass
class RunMetrics:
    """
    Metrics for a single agent run â€” tracks the full execution lifecycle.

    USAGE:
        metrics = RunMetrics(run_id="run_abc", task_kind="general")
        metrics.record_step()
        metrics.record_llm_call(duration_ms=1500.0)
        metrics.record_tool_call("browse_navigate", success=True, duration_ms=250.0)
        metrics.record_approval(granted=True)
        metrics.finish()
        print(metrics.to_dict())

    TIMING:
        Uses time.monotonic() for duration measurement. Monotonic clocks
        are guaranteed to move forward and are not affected by system
        clock adjustments (NTP, manual changes). This is critical for
        accurate duration measurement.
    """

    run_id: str
    task_kind: str = ""
    # monotonic timestamp when this run's metrics tracking started.
    started_at: float = field(default_factory=time.monotonic)
    ended_at: float | None = None
    step_count: int = 0
    llm_calls: int = 0
    llm_total_duration_ms: float = 0.0
    approval_requests: int = 0
    approvals_granted: int = 0
    approvals_rejected: int = 0
    # Each tool gets its own metrics sub-object.
    tool_metrics: dict[str, ToolMetric] = field(default_factory=dict)

    @property
    def total_duration_s(self) -> float:
        """Total run duration in seconds. Uses current time if not finished."""
        end = self.ended_at or time.monotonic()
        return end - self.started_at

    def record_step(self) -> None:
        """Increment the step counter (called once per agentic loop iteration)."""
        self.step_count += 1

    def record_llm_call(self, duration_ms: float) -> None:
        """
        Record an LLM API call.

        Args:
            duration_ms: How long the LLM call took in milliseconds.
        """
        self.llm_calls += 1
        self.llm_total_duration_ms += duration_ms

    def record_tool_call(self, tool_name: str, success: bool, duration_ms: float, error_type: str | None = None) -> None:
        """
        Record a tool call outcome.

        Creates a ToolMetric for the tool if it doesn't exist yet.

        Args:
            tool_name: Name of the tool.
            success: Whether the call succeeded.
            duration_ms: How long the call took.
            error_type: Exception class name if failed.
        """
        if tool_name not in self.tool_metrics:
            self.tool_metrics[tool_name] = ToolMetric(name=tool_name)
        self.tool_metrics[tool_name].record(success, duration_ms, error_type)

    def record_approval(self, granted: bool) -> None:
        """
        Record an approval decision.

        Args:
            granted: Whether the approval was granted (True) or rejected (False).
        """
        self.approval_requests += 1
        if granted:
            self.approvals_granted += 1
        else:
            self.approvals_rejected += 1

    def finish(self) -> None:
        """Mark the run as finished (records the end timestamp)."""
        self.ended_at = time.monotonic()

    def to_dict(self) -> dict[str, Any]:
        """Serialize all metrics to a dict for JSON persistence."""
        return {
            "run_id": self.run_id,
            "task_kind": self.task_kind,
            "total_duration_s": round(self.total_duration_s, 2),
            "step_count": self.step_count,
            "llm_calls": self.llm_calls,
            "llm_avg_duration_ms": round(self.llm_total_duration_ms / max(self.llm_calls, 1), 1),
            "approval_requests": self.approval_requests,
            "approvals_granted": self.approvals_granted,
            "approvals_rejected": self.approvals_rejected,
            "tools": {name: m.to_dict() for name, m in self.tool_metrics.items()},
        }


class MetricsCollector:
    """
    Collects metrics across multiple runs and exports aggregate dashboards.

    USAGE:
        collector = MetricsCollector(Path(".agent-home/metrics"))
        run_metrics = collector.start_run("run_abc", "general")
        # ... execute the run, recording metrics via run_metrics ...
        summary = collector.finish_run()
        dashboard = collector.export_dashboard()

    PERSISTENCE:
        - Per-run metrics: metrics/{run_id}.json
        - Rolling history: metrics/history.json (last 100 runs)
        - Dashboard: metrics/dashboard.json (aggregate stats)
    """

    def __init__(self, metrics_dir: Path) -> None:
        """
        Initialize the collector and load existing history.

        Args:
            metrics_dir: Directory for metrics files.
        """
        self.metrics_dir = metrics_dir
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self._current_run: RunMetrics | None = None
        self._history: list[dict[str, Any]] = []
        self._load_history()

    def _load_history(self) -> None:
        """
        Load the rolling history from disk.

        Silently handles missing or corrupt files â€” metrics are
        non-critical and shouldn't crash the agent.
        """
        history_path = self.metrics_dir / "history.json"
        if history_path.exists():
            try:
                data = json.loads(history_path.read_text(encoding="utf-8"))
                self._history = data.get("runs", [])
            except Exception:
                self._history = []

    def start_run(self, run_id: str, task_kind: str = "") -> RunMetrics:
        """
        Start tracking metrics for a new run.

        Args:
            run_id: The unique run identifier.
            task_kind: The type of task being executed.

        Returns:
            The RunMetrics instance for this run.
        """
        self._current_run = RunMetrics(run_id=run_id, task_kind=task_kind)
        return self._current_run

    @property
    def current(self) -> RunMetrics | None:
        """The currently active RunMetrics, or None if no run is active."""
        return self._current_run

    def finish_run(self) -> dict[str, Any]:
        """
        Finish the current run and persist its metrics.

        Returns:
            The run's metrics as a dict.
        """
        if not self._current_run:
            return {}
        self._current_run.finish()
        summary = self._current_run.to_dict()
        summary["finished_at"] = datetime.now(UTC).isoformat()

        # Save per-run metrics file.
        run_path = self.metrics_dir / f"{self._current_run.run_id}.json"
        write_json(run_path, summary)

        # Append to rolling history (keep last 100 runs).
        self._history.append(summary)
        self._save_history()
        self._current_run = None
        return summary

    def _save_history(self) -> None:
        """
        Save the rolling history, keeping only the last 100 runs.

        WHY 100?
            Balances between having enough data for trends and keeping
            the file size manageable. For production, consider a database.
        """
        write_json(self.metrics_dir / "history.json", {"runs": self._history[-100:]})

    def export_dashboard(self) -> dict[str, Any]:
        """
        Generate an aggregate dashboard from all historical runs.

        The dashboard includes:
        - Total runs, duration, steps, LLM calls
        - Per-run averages
        - Task kind distribution
        - Per-tool aggregate usage stats

        Returns:
            A dict with the full dashboard data.
        """
        if not self._history:
            return {"total_runs": 0}

        total_runs = len(self._history)
        total_duration = sum(r.get("total_duration_s", 0) for r in self._history)
        total_steps = sum(r.get("step_count", 0) for r in self._history)
        total_llm_calls = sum(r.get("llm_calls", 0) for r in self._history)

        # Aggregate task kind distribution.
        kind_counts: dict[str, int] = {}
        # Aggregate tool usage across all runs.
        all_tools: dict[str, dict[str, int | float]] = {}
        for run in self._history:
            kind = run.get("task_kind", "unknown")
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
            for tool_name, tool_data in run.get("tools", {}).items():
                if tool_name not in all_tools:
                    all_tools[tool_name] = {"calls": 0, "successes": 0, "failures": 0}
                all_tools[tool_name]["calls"] += tool_data.get("call_count", 0)
                all_tools[tool_name]["successes"] += tool_data.get("success_count", 0)
                all_tools[tool_name]["failures"] += tool_data.get("failure_count", 0)

        dashboard = {
            "total_runs": total_runs,
            "total_duration_s": round(total_duration, 1),
            "total_steps": total_steps,
            "total_llm_calls": total_llm_calls,
            "avg_duration_per_run_s": round(total_duration / total_runs, 1),
            "avg_steps_per_run": round(total_steps / total_runs, 1),
            "task_kind_distribution": kind_counts,
            "tool_usage": all_tools,
            "generated_at": datetime.now(UTC).isoformat(),
        }

        write_json(self.metrics_dir / "dashboard.json", dashboard)
        return dashboard


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Metrics provide the feedback loop for improving agent performance.
#   2. Per-tool granularity reveals which tools are slow or unreliable.
#   3. time.monotonic() is the correct choice for measuring durations.
#   4. Rolling history (last 100 runs) balances data availability and size.
#   5. The dashboard aggregates across runs for trend analysis.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   orchestrator.py starts/stops metrics. agentic_loop.py records each
#   step/tool/LLM call. cli.py displays the dashboard. The per-run JSON
#   files are read by replay.py for timeline visualization.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add token count tracking (requires LLM response metadata).
#   - Add cost estimation (tokens Ã— price per model).
#   - Consider Prometheus/StatsD export for real-time monitoring.
#   - Add percentile latencies (p50, p95, p99) instead of just averages.
#   - Add trend detection (is performance degrading over time?).
# =============================================================================

