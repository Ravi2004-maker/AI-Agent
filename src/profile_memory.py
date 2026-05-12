"""
=============================================================================
profile_memory.py — User Profile and Document Index Management
=============================================================================

ROLE IN THE SYSTEM:
    This module manages the user's persistent profile (identity, professional
    info, automation defaults) and indexes their documents (resumes, IDs,
    invoices, etc.). The profile is stored as YAML for human-editability,
    and the document index is a JSON cache with SHA-256 hashes for
    change detection.

    PROFILE STRUCTURE (master.yaml):
        - identity: name, email, phone, location
        - professional: headline, skills, education, experience
        - automation_defaults: job preferences, form field defaults

    DOCUMENT CATEGORIES (docs_dir subdirectories):
        resumes, ids, invoices, templates, notes, references

INTERACTIONS WITH OTHER MODULES:
    - form_tools.py: Uses profile data to auto-fill form fields.
    - config.py: AgentSettings provides profile_dir, docs_dir, cache_dir.
    - utils.py: sha256_file for document change detection.

LEARNING NOTES:
    - YAML is preferred over JSON for the profile because it supports
      comments and is easier for humans to edit manually.
    - SHA-256 hashing detects document changes without comparing content.
    - rglob("*") recursively walks the directory tree.
=============================================================================
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .config import AgentSettings
from .utils import sha256_file, write_json


class ProfileMemory:
    """
    Manages user profile and document index.

    USAGE:
        memory = ProfileMemory(settings)
        memory.init_profile()          # Create default profile + folders
        profile = memory.load_profile() # Read current profile
        index = memory.index_documents() # Scan and hash all documents
    """

    def __init__(self, settings: AgentSettings):
        self.settings = settings

    @property
    def master_profile_path(self) -> Path:
        """
        Path to the master profile file. Prefers YAML over JSON.

        WHY YAML FIRST?
            YAML supports comments and multiline strings, making it
            easier for users to edit by hand. JSON is supported as
            a fallback for programmatic access.
        """
        yaml_path = self.settings.profile_dir / "master.yaml"
        json_path = self.settings.profile_dir / "master.json"
        if yaml_path.exists():
            return yaml_path
        return json_path

    def init_profile(self) -> Path:
        """
        Create the default profile and document directory structure.

        IDEMPOTENT: Safe to call multiple times — only creates files/folders
        that don't already exist. Existing data is never overwritten.

        STRUCTURE CREATED:
            profile_dir/
                master.yaml          ← user identity and preferences
            docs_dir/
                resumes/             ← resume files
                ids/                 ← ID documents
                invoices/            ← invoice files
                templates/           ← form templates
                notes/               ← personal notes
                references/          ← reference letters

        Returns:
            Path to the master.yaml file.
        """
        master_yaml = self.settings.profile_dir / "master.yaml"
        if not master_yaml.exists():
            master_yaml.write_text(
                yaml.safe_dump(
                    {
                        "identity": {
                            "full_name": "",
                            "email": "",
                            "phone": "",
                            "location": "",
                        },
                        "professional": {
                            "headline": "",
                            "skills": [],
                            "education": [],
                            "experience": [],
                        },
                        "automation_defaults": {
                            "job_preferences": [],
                            "form_defaults": {},
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
        # Create document category directories.
        for folder in ("resumes", "ids", "invoices", "templates", "notes", "references"):
            (self.settings.docs_dir / folder).mkdir(parents=True, exist_ok=True)
        return master_yaml

    def load_profile(self) -> dict[str, Any]:
        """
        Load the user profile from YAML or JSON.

        Returns:
            Profile dict, or empty dict if no profile exists.

        LEARNING NOTE:
            yaml.safe_load() is used instead of yaml.load() to prevent
            arbitrary code execution from malicious YAML files.
            safe_load() only allows basic Python types (str, int, list, dict).
        """
        path = self.master_profile_path
        if not path.exists():
            return {}
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            return json.loads(text)
        return yaml.safe_load(text) or {}

    def index_documents(self) -> dict[str, Any]:
        """
        Scan all documents in docs_dir and build an index with metadata.

        FOR EACH FILE, RECORDS:
            - path: Absolute file path.
            - name: Filename.
            - category: Parent directory name (e.g., "resumes").
            - size: File size in bytes.
            - sha256: Content hash for change detection.

        WHY SHA-256 HASHING?
            If a document is modified, its SHA-256 changes. This lets the
            agent detect when a resume has been updated, for example,
            without comparing file contents byte-by-byte.

        Returns:
            Dict with profile_path and documents list. Also writes the
            index to cache_dir/profile_index.json.
        """
        records: list[dict[str, Any]] = []
        for file_path in self.settings.docs_dir.rglob("*"):
            if not file_path.is_file():
                continue
            records.append(
                {
                    "path": str(file_path),
                    "name": file_path.name,
                    # Parent directory name as category (e.g., "resumes").
                    "category": file_path.parent.name,
                    "size": file_path.stat().st_size,
                    "sha256": sha256_file(file_path),
                }
            )
        payload = {
            "profile_path": str(self.master_profile_path),
            "documents": records,
        }
        write_json(self.settings.cache_dir / "profile_index.json", payload)
        return payload


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. YAML profile for human-editable user data (identity, professional, defaults).
#   2. Document indexing with SHA-256 for change detection.
#   3. Idempotent init_profile() creates structure without overwriting.
#   4. yaml.safe_load() prevents arbitrary code execution.
#   5. rglob("*") for recursive directory traversal.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   form_tools.py reads the profile to auto-fill forms. The document index
#   enables the agent to know what documents are available (e.g., which
#   resume to attach to a job application).
#
# IMPROVEMENT SUGGESTIONS:
#   - Add document content extraction (parse PDF text for search).
#   - Add profile validation (required fields, email format).
#   - Add profile versioning (track changes over time).
#   - Support multiple profiles (work, personal, etc.).
# =============================================================================
