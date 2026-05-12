"""
=============================================================================
utils.py — Shared Utility Functions
=============================================================================

ROLE IN THE SYSTEM:
    This module provides small, reusable helper functions used across the
    entire agent codebase. It is the lowest-level module with zero internal
    dependencies — every other module can safely import from here without
    creating circular imports.

    Functions here handle:
    - ID generation (prefixed UUIDs for runs, artifacts, etc.)
    - JSON serialization to files (single-file and append-only JSONL)
    - Cryptographic hashing (SHA-256 for files and text)
    - String normalization (slugify, safe filenames)
    - URL resolution (relative → absolute)
    - Directory mirroring (for browser profile cloning)

INTERACTIONS WITH OTHER MODULES:
    - config.py uses these for path construction
    - storage.py uses write_json/append_jsonl for persistence
    - artifact_store.py uses sha256_file for content-addressed artifacts
    - video_tools.py uses sha256_file for download deduplication
    - browser.py uses mirror_tree for profile cloning
    - Nearly every module uses new_id() for generating unique identifiers

LEARNING NOTES:
    - This pattern of a "utils" module is common in Python projects. Keep it
      dependency-free to avoid circular imports.
    - All functions are pure (no global state), making them easy to test.
=============================================================================
"""

from __future__ import annotations
# `from __future__ import annotations` enables postponed evaluation of
# type annotations (PEP 563). This allows using `str | None` syntax
# in Python 3.9+ and forward-referencing types not yet defined.

import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse


# ---------------------------------------------------------------------------
# ID Generation
# ---------------------------------------------------------------------------

def new_id(prefix: str) -> str:
    """
    Generate a unique, prefixed identifier for runs, artifacts, events, etc.

    WHY A PREFIXED UUID?
        Raw UUIDs are long and opaque. Prefixing with a human-readable label
        (e.g., "run_", "art_", "evt_") makes log scanning and debugging much
        easier — you can tell what kind of object an ID refers to at a glance.

    Args:
        prefix: A short label like "run", "art", "evt", "step", etc.

    Returns:
        A string like "run_a1b2c3d4e5f6" — the prefix plus the first 12 hex
        characters of a UUID4. 12 hex chars = 48 bits of entropy, which is
        sufficient for collision avoidance in a single-agent system.

    PRODUCTION NOTE:
        For distributed systems with millions of IDs, you'd want the full
        UUID or a ULID (time-sortable). Here, 12 hex chars is a pragmatic
        trade-off between readability and uniqueness.
    """
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# JSON File I/O
# ---------------------------------------------------------------------------

def write_json(path: Path, payload: dict[str, Any]) -> None:
    """
    Write a Python dictionary as pretty-printed JSON to a file.

    This creates parent directories if they don't exist, so callers don't
    need to worry about directory creation — a common "just make it work"
    pattern in production code.

    Args:
        path: Target file path (directories created automatically).
        payload: The dictionary to serialize.

    LEARNING NOTES:
        - `json.dumps(indent=2)` produces human-readable output with 2-space
          indentation. In high-throughput scenarios, you'd omit `indent` for
          smaller file sizes.
        - `default=str` is a safety net: if a value isn't JSON-serializable
          (e.g., datetime, Path), it's converted to its string representation
          instead of raising TypeError. This is pragmatic but lossy — you
          can't round-trip the value back to its original type.
        - `encoding="utf-8"` is explicit for cross-platform compatibility.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """
    Append a single JSON object as one line to a JSONL (JSON Lines) file.

    JSONL FORMAT:
        Each line is a valid JSON object. The file as a whole is NOT valid
        JSON — it's a newline-delimited stream. This format is ideal for:
        - Append-only logs (events, audit trails)
        - Streaming large datasets
        - Crash-safe logging (each line is independently parseable)

    Args:
        path: Target file path (directories created automatically).
        payload: The dictionary to serialize and append.

    WHY JSONL OVER JSON?
        JSON arrays require the entire file to be valid — a crash mid-write
        corrupts the whole file. JSONL is crash-resilient: you can append
        one record at a time, and a crash only loses the last (incomplete)
        line. This is why audit logs and event streams use JSONL.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")


# ---------------------------------------------------------------------------
# Cryptographic Hashing
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    """
    Compute the SHA-256 hash of a file, reading it in 1 MB chunks.

    WHY CHUNK-BASED READING?
        Reading the entire file into memory would OOM on large downloads
        (videos can be GBs). The `iter(lambda: handle.read(chunk_size), b"")`
        idiom reads chunks until EOF (empty bytes), updating the hash
        incrementally. Memory usage is constant regardless of file size.

    Args:
        path: Path to the file to hash.

    Returns:
        A 64-character lowercase hex string (e.g., "a1b2c3...").

    PRODUCTION USE CASES:
        - Content-addressed storage: same content always produces same hash,
          enabling deduplication (video_tools.py uses this).
        - Integrity verification: compare hash before/after transfer.
        - Cache keys: use hash as filename for deterministic caching.
    """
    digest = hashlib.sha256()
    # iter(callable, sentinel) repeatedly calls callable until it returns
    # the sentinel value. Here, handle.read() returns b"" at EOF.
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    """
    Compute the SHA-256 hash of a text string.

    Args:
        value: The text to hash.

    Returns:
        A 64-character lowercase hex string.

    USE CASE:
        Used for deduplicating text content, generating deterministic IDs
        from content, and fingerprinting documents in profile_memory.py.
    """
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# String Normalization
# ---------------------------------------------------------------------------

def slugify(value: str) -> str:
    """
    Convert a string to a URL/filesystem-safe "slug" format.

    EXAMPLES:
        "Hello World!"  → "hello-world"
        "My Task #1"    → "my-task-1"
        "  spaces  "    → "spaces"
        "!!!@@@"        → "item"  (fallback for empty results)

    ALGORITHM:
        1. Strip leading/trailing whitespace
        2. Convert to lowercase
        3. Replace any run of non-alphanumeric characters with a single hyphen
        4. Strip leading/trailing hyphens
        5. Return "item" if the result is empty (safety fallback)

    Args:
        value: The string to slugify.

    Returns:
        A lowercase, hyphen-separated string safe for use in URLs and filenames.
    """
    normalized = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return normalized or "item"


def safe_filename_from_url(url: str, fallback_extension: str = ".bin") -> str:
    """
    Extract a filename from a URL, with a fallback for URLs without one.

    EXAMPLES:
        "https://example.com/video.mp4"  → "video.mp4"
        "https://example.com/page"       → "download.bin"
        "https://example.com/"           → "download.bin"

    Args:
        url: The URL to extract a filename from.
        fallback_extension: Extension to use if no filename is found.

    Returns:
        A filename string (not a full path — just the name component).

    LEARNING NOTE:
        urlparse() splits a URL into components (scheme, netloc, path, etc.).
        We only need the path component, then Path().name extracts the last
        segment. This is a common pattern in download managers.
    """
    parsed = urlparse(url)
    name = Path(parsed.path).name or f"download{fallback_extension}"
    return name


# ---------------------------------------------------------------------------
# URL Resolution
# ---------------------------------------------------------------------------

def resolve_url(base_url: str, candidate: str) -> str:
    """
    Resolve a potentially relative URL against a base URL.

    EXAMPLES:
        resolve_url("https://example.com/page/", "../other") → "https://example.com/other"
        resolve_url("https://example.com/page/", "https://cdn.com/img.png") → "https://cdn.com/img.png"

    Args:
        base_url: The absolute base URL (e.g., the current page).
        candidate: A relative or absolute URL to resolve.

    Returns:
        An absolute URL string.

    WHY THIS MATTERS:
        Web pages contain relative links (href="/about", src="./image.png").
        To follow those links or download their resources, you must resolve
        them against the page's URL. Python's urljoin handles this correctly,
        including edge cases like protocol-relative URLs (//cdn.example.com).
    """
    return urljoin(base_url, candidate)


# ---------------------------------------------------------------------------
# Directory Operations
# ---------------------------------------------------------------------------

def mirror_tree(source: Path, target: Path, ignore_patterns: list[str] | None = None) -> None:
    """
    Create an exact copy of a directory tree, optionally excluding patterns.

    This is used primarily for cloning browser profiles (Chrome user data
    directories) so the agent can work with a real browser profile without
    modifying the original.

    Args:
        source: The directory to copy from.
        target: The destination directory (will be recreated from scratch).
        ignore_patterns: Glob patterns to exclude (e.g., ["Cache", "*.log"]).

    BEHAVIOR:
        - If source doesn't exist, this is a no-op (silent return).
        - If target exists, it's DELETED first, then recreated.
        - Uses shutil.ignore_patterns for glob-based filtering.

    PRODUCTION NOTE:
        This is a destructive operation on the target directory. In a
        concurrent system, you'd want file locks. Here it's safe because
        browser profiles are cloned once at startup.
    """
    if not source.exists():
        return
    if target.exists():
        shutil.rmtree(target)
    ignore = shutil.ignore_patterns(*(ignore_patterns or []))
    shutil.copytree(source, target, ignore=ignore)


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. This module is the "atomic" building block — zero internal deps.
#   2. Functions are small, pure, and single-purpose (Unix philosophy).
#   3. The JSONL pattern (append_jsonl) is a production-grade approach to
#      crash-resilient logging used throughout this system.
#   4. Chunked file hashing (sha256_file) handles arbitrarily large files
#      with constant memory — a pattern every backend engineer should know.
#   5. The `default=str` JSON safety net is pragmatic but should be used
#      knowingly — it silently loses type information.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   This is the foundation layer. Every module above uses at least one
#   function from here. Think of it as the "stdlib extension" for this
#   project — small utilities that don't warrant their own module.
# =============================================================================
