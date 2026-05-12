"""
=============================================================================
context_builder.py — Run Context Factory
=============================================================================

ROLE IN THE SYSTEM:
    This module creates a RunContext for each task execution. The RunContext
    is the "envelope" that carries all metadata about a single run: its ID,
    the original task, and the directory paths where outputs are stored.

    DIRECTORY STRUCTURE (per run):
        runs_dir/{run_id}/
            screenshots/   ← browser screenshots
            dom/           ← HTML DOM snapshots
            network/       ← network request logs
            artifacts/     ← registered artifacts (manifests)
            exports/       ← final output files (CSV, JSON, etc.)

INTERACTIONS WITH OTHER MODULES:
    - runtime.py: Calls build_run_context() before dispatching tasks.
    - models.py: RunContext is a Pydantic model with all run metadata.
    - utils.py: new_id("run") generates a unique run identifier.
    - All services receive the RunContext and write outputs to its directories.

LEARNING NOTES:
    - Each run gets its own isolated directory tree — no cross-run contamination.
    - mkdir(parents=True, exist_ok=True) creates the entire path, and is
      idempotent (safe to call if directories already exist).
    - Paths are stored as strings in RunContext (Pydantic serializes them easily).
=============================================================================
"""

from __future__ import annotations

from pathlib import Path

from .config import AgentSettings
from .models import RunContext, TaskRequest
from .utils import new_id


def build_run_context(settings: AgentSettings, task: TaskRequest) -> RunContext:
    """
    Create a RunContext with a unique ID and isolated directory tree.

    Each run gets its own directory under runs_dir/{run_id}/ with
    subdirectories for different output types. This isolation ensures:
    - No file name collisions between concurrent runs.
    - Easy cleanup (delete one run directory).
    - Clear audit trail (each run's outputs are self-contained).

    Args:
        settings: Global agent settings (provides runs_dir base path).
        task: The task request that triggered this run.

    Returns:
        A fully initialized RunContext with all directory paths set.

    LEARNING NOTE:
        new_id("run") generates a unique ID like "run_abc123def456".
        The prefix makes IDs self-documenting — you can tell what kind
        of object an ID refers to just by looking at it.
    """
    run_id = new_id("run")
    run_dir = settings.runs_dir / run_id
    screenshots_dir = run_dir / "screenshots"
    dom_dir = run_dir / "dom"
    network_dir = run_dir / "network"
    artifacts_dir = run_dir / "artifacts"
    exports_dir = run_dir / "exports"
    # Create all directories. parents=True creates intermediate dirs,
    # exist_ok=True prevents errors if they already exist.
    for directory in (run_dir, screenshots_dir, dom_dir, network_dir, artifacts_dir, exports_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return RunContext(
        run_id=run_id,
        task=task,
        run_dir=str(run_dir),
        artifacts_dir=str(artifacts_dir),
        screenshots_dir=str(screenshots_dir),
        dom_dir=str(dom_dir),
        network_dir=str(network_dir),
        exports_dir=str(exports_dir),
    )


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Each run gets an isolated directory tree under runs_dir/{run_id}/.
#   2. Six subdirectories organize different output types.
#   3. new_id() generates unique, prefixed identifiers.
#   4. mkdir(parents=True, exist_ok=True) is idempotent directory creation.
#   5. Paths stored as strings for Pydantic serialization.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   runtime.py → build_run_context() → RunContext → passed to orchestrator →
#   passed to all services. Every service writes to the RunContext's directories.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add cleanup of old runs (delete runs older than N days).
#   - Add disk space checks before creating directories.
#   - Consider using tempfile for runs that should be auto-cleaned.
# =============================================================================
