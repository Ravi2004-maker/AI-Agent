"""
=============================================================================
memory_store.py — Cross-Run Persistent Memory
=============================================================================

ROLE IN THE SYSTEM:
    This module provides persistent memory across agent runs, allowing
    the agent to:

    1. Remember past tasks and their outcomes
    2. Store user preferences discovered during interactions
    3. Retrieve relevant context from previous runs
    4. Build up knowledge over time (like conversation history)

    This is what makes the agent feel "intelligent" across sessions —
    it doesn't forget what it learned yesterday.

STORAGE:
    Simple JSON file-based storage under .agent-home/memory/:
    - runs.jsonl: One JSON line per completed run summary
    - preferences.json: User preferences learned over time
    - facts.json: Facts about the user (name, email, etc.)

INTERACTIONS WITH OTHER MODULES:
    - orchestrator.py: Saves run summaries after execution
    - agentic_loop.py: Retrieves relevant context for planning
    - planner.py: Uses memory for better task classification
    - config.py: Memory directory under agent_home
=============================================================================
"""

from __future__ import annotations

import json
from datetime import datetime, UTC
from pathlib import Path
from typing import Any


class MemoryStore:
    """
    Cross-run persistent memory for the agent.

    Stores run summaries, user preferences, and learned facts
    in JSON files under .agent-home/memory/.
    """

    def __init__(self, memory_dir: Path) -> None:
        self.memory_dir = memory_dir
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self._runs_path = memory_dir / "runs.jsonl"
        self._preferences_path = memory_dir / "preferences.json"
        self._facts_path = memory_dir / "facts.json"

    # ------------------------------------------------------------------
    # Run History
    # ------------------------------------------------------------------

    def save_run_summary(
        self,
        run_id: str,
        task_prompt: str,
        task_kind: str,
        status: str,
        final_answer: str | None = None,
        steps_taken: int = 0,
        url: str | None = None,
        plan: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Save a summary of a completed run to persistent storage.

        Each run is stored as a single JSON line in runs.jsonl.
        """
        summary = {
            "run_id": run_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "task_prompt": task_prompt[:500],
            "task_kind": task_kind,
            "status": status,
            "final_answer": (final_answer or "")[:1000],
            "steps_taken": steps_taken,
            "url": url,
            "plan": plan or [],
            "metadata": metadata or {},
        }
        with self._runs_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, default=str) + "\n")
        # Auto-prune to prevent unbounded growth
        self._prune_runs(max_entries=100)

    def _prune_runs(self, max_entries: int = 100) -> None:
        """Keep only the most recent `max_entries` run summaries."""
        if not self._runs_path.exists():
            return
        try:
            lines = self._runs_path.read_text(encoding="utf-8").strip().split("\n")
            if len(lines) > max_entries:
                pruned = lines[-max_entries:]
                self._runs_path.write_text("\n".join(pruned) + "\n", encoding="utf-8")
        except Exception:
            pass  # Pruning is non-critical

    def get_recent_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        """
        Retrieve the most recent run summaries.
        """
        if not self._runs_path.exists():
            return []
        runs = []
        try:
            with self._runs_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            runs.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
        except Exception:
            return []
        return runs[-limit:]

    def search_runs(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """
        Search past runs by keyword in task_prompt or final_answer.
        """
        query_lower = query.lower()
        all_runs = self.get_recent_runs(limit=100)
        matches = []
        for run in all_runs:
            prompt = run.get("task_prompt", "").lower()
            answer = run.get("final_answer", "").lower()
            if query_lower in prompt or query_lower in answer:
                matches.append(run)
        return matches[-limit:]

    def get_context_for_task(self, task_prompt: str) -> str:
        """
        Build relevant context from past runs for a new task.

        Returns a formatted string of relevant past experiences
        that the agent can use for better planning.
        """
        relevant = self.search_runs(task_prompt, limit=3)
        if not relevant:
            return ""

        lines = ["## Relevant Past Experiences"]
        for run in relevant:
            status_emoji = "✓" if run["status"] == "completed" else "✗"
            lines.append(
                f"- [{status_emoji}] \"{run['task_prompt'][:100]}\" "
                f"({run['status']}, {run['steps_taken']} steps)"
            )
            if run.get("final_answer"):
                lines.append(f"  Result: {run['final_answer'][:150]}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # User Preferences
    # ------------------------------------------------------------------

    def save_preference(self, key: str, value: Any) -> None:
        """
        Save a user preference (e.g., preferred language, resume path).
        """
        prefs = self._load_json(self._preferences_path)
        prefs[key] = value
        prefs["_updated_at"] = datetime.now(UTC).isoformat()
        self._save_json(self._preferences_path, prefs)

    def get_preference(self, key: str, default: Any = None) -> Any:
        """
        Retrieve a user preference.
        """
        prefs = self._load_json(self._preferences_path)
        return prefs.get(key, default)

    def get_all_preferences(self) -> dict[str, Any]:
        """
        Retrieve all user preferences.
        """
        return self._load_json(self._preferences_path)

    # ------------------------------------------------------------------
    # Facts (things learned about the user)
    # ------------------------------------------------------------------

    def save_fact(self, key: str, value: str) -> None:
        """
        Save a fact about the user (e.g., name, email, location).
        """
        facts = self._load_json(self._facts_path)
        facts[key] = value
        facts["_updated_at"] = datetime.now(UTC).isoformat()
        self._save_json(self._facts_path, facts)

    def get_fact(self, key: str, default: str = "") -> str:
        """
        Retrieve a fact about the user.
        """
        facts = self._load_json(self._facts_path)
        return facts.get(key, default)

    def get_all_facts(self) -> dict[str, Any]:
        """
        Retrieve all facts about the user.
        """
        return self._load_json(self._facts_path)

    def build_user_context(self) -> str:
        """
        Build a user context string from preferences and facts.
        """
        facts = self.get_all_facts()
        prefs = self.get_all_preferences()

        lines = []
        if facts:
            user_facts = {k: v for k, v in facts.items() if not k.startswith("_")}
            if user_facts:
                lines.append("## Known User Information")
                for k, v in user_facts.items():
                    lines.append(f"- {k}: {v}")

        if prefs:
            user_prefs = {k: v for k, v in prefs.items() if not k.startswith("_")}
            if user_prefs:
                lines.append("\n## User Preferences")
                for k, v in user_prefs.items():
                    lines.append(f"- {k}: {v}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_json(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, Exception):
            return {}

    def _save_json(self, path: Path, data: dict[str, Any]) -> None:
        path.write_text(
            json.dumps(data, indent=2, default=str),
            encoding="utf-8",
        )
