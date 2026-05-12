"""
=============================================================================
storage.py — SQLite Persistence Layer for Runs, Artifacts, and Approvals
=============================================================================

ROLE IN THE SYSTEM:
    This module provides the ONLY database access in the entire agent.
    It wraps SQLite3 (Python's built-in database) to persist:
    - Runs: task execution history with status tracking
    - Artifacts: metadata about files produced during runs
    - Approvals: human approval decisions with full audit trail

    It's the "single source of truth" for historical data. Other modules
    (replay, metrics, CLI) query this to display past runs.

ARCHITECTURE PATTERN:
    This follows the "Repository Pattern" — all database access goes through
    this single class. No other module writes SQL directly. This:
    1. Centralizes schema management (SCHEMA constant).
    2. Makes the database swappable (could replace SQLite with PostgreSQL).
    3. Simplifies testing (mock the repository, not raw SQL).

INTERACTIONS WITH OTHER MODULES:
    - runtime.py: Creates the RunRepository instance.
    - orchestrator.py: Calls create_run(), update_run_status(), add_artifact().
    - approval.py: Calls upsert_approval() to record approval decisions.
    - artifact_store.py: Calls add_artifact() to register new artifacts.
    - replay.py: Calls list_runs() and get_run() for timeline display.
    - cli.py: Calls list_runs() for the `runs list` command.

LEARNING NOTES:
    - SQLite is perfect for single-user/local applications. It's zero-config,
      file-based, and handles the workload of a personal agent easily.
    - The `json()` SQL function is SQLite's JSON extension — it validates
      that the metadata string is valid JSON before storing it.
    - `row_factory = sqlite3.Row` makes rows behave like dicts (access by
      column name), which is much more readable than tuple indexing.
=============================================================================
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import ApprovalCheckpoint, ArtifactManifest, RunContext, RunStatus, TaskRequest
from .utils import write_json


# =========================================================================
# Database Schema
# =========================================================================
# This SQL creates the three tables if they don't exist.
# Using CREATE TABLE IF NOT EXISTS makes this idempotent — safe to call
# on every startup without losing existing data.
#
# DESIGN DECISIONS:
# - TEXT PRIMARY KEY for IDs (not INTEGER AUTOINCREMENT) because we use
#   prefixed UUIDs (e.g., "run_a1b2c3d4") for human-readable logging.
# - JSON columns stored as TEXT with json() validation — SQLite's JSON
#   extension ensures valid JSON without a dedicated JSON type.
# - Timestamps stored as ISO 8601 strings — sortable and human-readable.

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  task_kind TEXT NOT NULL,
  prompt TEXT,
  status TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  run_dir TEXT NOT NULL,
  metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
  artifact_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  path TEXT NOT NULL,
  created_at TEXT NOT NULL,
  metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approvals (
  run_id TEXT PRIMARY KEY,
  step TEXT NOT NULL,
  action_summary TEXT NOT NULL,
  target TEXT,
  status TEXT NOT NULL,
  requested_at TEXT NOT NULL,
  resolved_at TEXT,
  resolution_note TEXT,
  evidence_json TEXT NOT NULL
);
"""


class RunRepository:
    """
    SQLite-backed repository for persisting run history, artifacts, and approvals.

    USAGE:
        repo = RunRepository(Path(".agent-home/agent.db"))
        repo.create_run(context)
        repo.update_run_status(context, RunStatus.SUCCEEDED)

    THREAD SAFETY:
        Each method creates its own connection (via _connect()). This is
        safe for the single-threaded async model used here. For multi-threaded
        access, you'd want connection pooling or a dedicated DB thread.
    """

    def __init__(self, database_path: Path):
        """
        Initialize the repository and create tables if they don't exist.

        Args:
            database_path: Path to the SQLite database file.
        """
        self.database_path = database_path
        # Ensure the parent directory exists (important for first run).
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        # executescript() runs multiple SQL statements in one call.
        # This creates all three tables on first run.
        with sqlite3.connect(self.database_path) as connection:
            connection.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        """
        Create a new SQLite connection with dict-like row access.

        LEARNING NOTE:
            `row_factory = sqlite3.Row` makes each row behave like a
            dict — you can access columns by name (row["run_id"]) instead
            of by index (row[0]). This makes the code much more readable.
        """
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def create_run(self, context: RunContext) -> None:
        """
        Persist a new run to the database AND write a JSON sidecar file.

        WHY DUAL STORAGE?
            1. SQLite: for querying ("show all failed runs from last week").
            2. JSON file: for human browsing and tool access. Each run
               directory has a `run.json` that's self-contained.

        Args:
            context: The RunContext to persist.
        """
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO runs(run_id, task_kind, prompt, status, created_at, updated_at, run_dir, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, json(?))
                """,
                (
                    context.run_id,
                    context.task.kind.value,     # Enum → string for storage
                    context.task.prompt,
                    context.status.value,         # Enum → string
                    context.created_at.isoformat(),  # datetime → ISO string
                    context.updated_at.isoformat(),
                    context.run_dir,
                    context.model_dump_json(),    # Full Pydantic model → JSON
                ),
            )
        # Also write a human-readable JSON file in the run directory.
        write_json(Path(context.run_dir) / "run.json", context.model_dump(mode="json"))

    def update_run_status(self, context: RunContext, status: RunStatus) -> None:
        """
        Update a run's status and timestamp in both DB and JSON file.

        Args:
            context: The RunContext to update (modified in-place).
            status: The new status.
        """
        context.status = status
        context.updated_at = datetime.now(UTC)
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE runs SET status = ?, updated_at = ?, metadata_json = json(?)
                WHERE run_id = ?
                """,
                (
                    status.value,
                    context.updated_at.isoformat(),
                    context.model_dump_json(),
                    context.run_id,
                ),
            )
        write_json(Path(context.run_dir) / "run.json", context.model_dump(mode="json"))

    def add_artifact(self, run_id: str, artifact: ArtifactManifest) -> None:
        """
        Register an artifact (screenshot, download, export, etc.) in the database.

        Args:
            run_id: Which run this artifact belongs to.
            artifact: The artifact metadata to persist.
        """
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO artifacts(artifact_id, run_id, kind, path, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, json(?))
                """,
                (
                    artifact.artifact_id,
                    run_id,
                    artifact.kind.value,
                    artifact.path,
                    artifact.created_at.isoformat(),
                    artifact.model_dump_json(),
                ),
            )

    def upsert_approval(self, approval: ApprovalCheckpoint) -> None:
        """
        Insert or update an approval checkpoint.

        UPSERT PATTERN:
            INSERT ... ON CONFLICT(run_id) DO UPDATE means:
            - First time: INSERT a new row.
            - Subsequent times: UPDATE the existing row.
            This is because each run has at most one active approval at a time.

        Args:
            approval: The ApprovalCheckpoint to persist or update.
        """
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO approvals(run_id, step, action_summary, target, status, requested_at, resolved_at, resolution_note, evidence_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, json(?))
                ON CONFLICT(run_id) DO UPDATE SET
                  step = excluded.step,
                  action_summary = excluded.action_summary,
                  target = excluded.target,
                  status = excluded.status,
                  requested_at = excluded.requested_at,
                  resolved_at = excluded.resolved_at,
                  resolution_note = excluded.resolution_note,
                  evidence_json = excluded.evidence_json
                """,
                (
                    approval.run_id,
                    approval.step,
                    approval.action_summary,
                    approval.target,
                    approval.status.value,
                    approval.requested_at.isoformat(),
                    approval.resolved_at.isoformat() if approval.resolved_at else None,
                    approval.resolution_note,
                    approval.model_dump_json(),
                ),
            )

    def list_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        """
        List recent runs, newest first.

        Args:
            limit: Maximum number of runs to return.

        Returns:
            List of dicts with run metadata (not the full metadata_json).
        """
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT run_id, task_kind, prompt, status, created_at, updated_at, run_dir
                FROM runs ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """
        Get a single run by ID, including full metadata.

        Args:
            run_id: The run to look up.

        Returns:
            A dict with all run columns, or None if not found.
        """
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT run_id, task_kind, prompt, status, created_at, updated_at, run_dir, metadata_json
                FROM runs WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        return dict(row) if row else None


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Repository Pattern centralizes all database access in one class.
#   2. SQLite is the right choice for a local, single-user agent system.
#   3. Dual storage (SQLite + JSON files) gives both queryability and
#      human-readable access to run data.
#   4. The UPSERT pattern (INSERT ... ON CONFLICT) avoids race conditions
#      when updating approval status.
#   5. `row_factory = sqlite3.Row` is the key to readable SQLite code in
#      Python — always use it.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   This is the persistence layer. The orchestrator writes data here,
#   and the CLI/replay/metrics modules read it back. Without this module,
#   the agent would have no memory of past runs.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add indexes on (run_id, kind) in artifacts for faster lookups.
#   - Consider adding a `runs_fts` FTS5 table for full-text search on prompts.
#   - For multi-user scenarios, migrate to PostgreSQL with SQLAlchemy.
#   - Add connection pooling for concurrent access (currently single-threaded).
# =============================================================================
