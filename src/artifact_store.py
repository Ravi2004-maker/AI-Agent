"""
=============================================================================
artifact_store.py — Artifact Registration and Manifest Management
=============================================================================

ROLE IN THE SYSTEM:
    This module registers artifacts (files produced during a run) in both
    the SQLite database and as individual JSON manifest files. Every file
    the agent produces — screenshots, DOM snapshots, downloads, exports —
    is registered here for traceability.

    DUAL STORAGE:
        1. SQLite: via RunRepository.add_artifact() for querying.
        2. JSON file: written to artifacts_dir/{artifact_id}.json for
           human inspection and external tool consumption.

INTERACTIONS WITH OTHER MODULES:
    - storage.py: RunRepository persists artifact records to SQLite.
    - models.py: ArtifactManifest and ArtifactKind define the schema.
    - utils.py: new_id() generates artifact identifiers, write_json() for manifests.
    - All services (scrape, video, form, browser) call register() for every output.

LEARNING NOTES:
    - **metadata is captured as arbitrary key-value pairs, letting each
      service record service-specific info (e.g., source_url, purpose).
    - ArtifactKind enum categorizes artifacts (DOM, SCREENSHOT, DOWNLOAD, etc.).
    - model_dump(mode="json") converts Pydantic models to JSON-serializable dicts.
=============================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import ArtifactKind, ArtifactManifest, RunContext
from .storage import RunRepository
from .utils import new_id, write_json


class ArtifactStore:
    """
    Registers artifacts in SQLite and writes JSON manifest files.

    USAGE:
        store = ArtifactStore(repository)
        manifest = store.register(
            context,
            ArtifactKind.SCREENSHOT,
            Path("screenshot.png"),
            source_url="https://example.com",
            purpose="page_capture",
        )
    """

    def __init__(self, repository: RunRepository):
        self.repository = repository

    def register(self, context: RunContext, kind: ArtifactKind, path: Path, **metadata: Any) -> ArtifactManifest:
        """
        Register an artifact — stores in SQLite and writes a JSON manifest.

        DUAL STORAGE STRATEGY:
            1. SQLite (via repository.add_artifact): Enables querying
               artifacts by run_id, kind, etc.
            2. JSON manifest file: Human-readable, can be consumed by
               external tools without database access.

        Args:
            context: The run context (provides run_id and artifacts_dir).
            kind: The type of artifact (DOM, SCREENSHOT, DOWNLOAD, etc.).
            path: Path to the artifact file.
            **metadata: Arbitrary metadata (source_url, purpose, etc.).

        Returns:
            The ArtifactManifest with generated artifact_id.

        LEARNING NOTE:
            **metadata captures any extra keyword arguments as a dict.
            This is Python's "keyword arguments unpacking" — callers can
            pass any metadata they want without changing the function signature.
        """
        artifact = ArtifactManifest(
            artifact_id=new_id("artifact"),
            kind=kind,
            path=str(path),
            metadata=metadata,
        )
        # Persist to SQLite for querying.
        self.repository.add_artifact(context.run_id, artifact)
        # Write JSON manifest for human inspection and external tools.
        manifest_path = Path(context.artifacts_dir) / f"{artifact.artifact_id}.json"
        write_json(manifest_path, artifact.model_dump(mode="json"))
        return artifact


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Dual storage: SQLite for queries, JSON manifests for readability.
#   2. **metadata lets callers attach arbitrary key-value pairs.
#   3. ArtifactKind enum categorizes different artifact types.
#   4. Every artifact gets a unique ID for traceability.
#   5. model_dump(mode="json") for Pydantic → JSON serialization.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   All services call ArtifactStore.register() for every file they produce.
#   The orchestrator receives the store via the tool_context. The replay
#   module reads artifacts back for inspection.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add artifact cleanup (delete artifacts older than N days).
#   - Add artifact size tracking (total disk usage per run).
#   - Add content-type detection for artifact files.
#   - Consider adding artifact checksums for integrity verification.
# =============================================================================
