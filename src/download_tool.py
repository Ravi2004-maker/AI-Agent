"""
=============================================================================
download_tool.py â€” File Download Tools for the Agentic Loop
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 2 download tools:

    1. download_file: Download a file from a URL with resumable HTTP.
    2. download_check_duplicate: Check if a file with the same hash exists.

    Both tools support content-based deduplication via SHA-256 hashing.

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers each function.
    - httpx: Async HTTP client with streaming support.
    - utils.py: safe_filename_from_url() generates safe filenames.
    - models.py: RiskLevel.MEDIUM for download_file (requires approval).

LEARNING NOTES:
    - Resumable downloads: HTTP Range header lets us continue from where
      we left off if the download is interrupted.
    - .part file pattern: Download to a temporary .part file, then rename
      to final name on completion â€” prevents partial files from being
      mistaken for complete downloads.
    - SHA-256 hashing: Content-based deduplication (same content = same hash).
=============================================================================
"""



from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import httpx

from ..models import RiskLevel, ToolParameter
from ..utils import new_id, safe_filename_from_url
from . import register_tool


@register_tool(
    name="download_file",
    description="Download a file from a URL and save it locally. Returns the local path and SHA-256 hash.",
    parameters=[
        ToolParameter(name="url", description="Direct URL of the file to download.", type="string"),
        ToolParameter(name="filename", description="Optional filename override.", type="string", required=False, default=""),
    ],
    risk_level=RiskLevel.MEDIUM,
    requires_approval=True,
    category="download",
)
async def download_file(url: str, filename: str = "", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Download a file with resumable HTTP and SHA-256 deduplication.

    FLOW:
        1. Check if file already exists (skip if so).
        2. Check for .part file (resume from existing bytes).
        3. Set Range header if resuming.
        4. Stream download to .part file.
        5. Rename .part to final filename.
        6. Compute SHA-256 hash.

    RESUMABLE DOWNLOADS:
        If a .part file exists, we send "Range: bytes={existing}-" header.
        If the server supports ranges (HTTP 206), we append to the file.
        Otherwise, we start fresh (HTTP 200).

    LEARNING NOTE:
        .part file prevents partial downloads from being mistaken for
        complete files. The atomic rename (.part â†’ final) ensures only
        complete files exist with the final name.
    """
    run_context = _context["run_context"]
    download_dir = Path(run_context.exports_dir)
    download_dir.mkdir(parents=True, exist_ok=True)
    target_name = filename or safe_filename_from_url(url)
    target_path = download_dir / target_name
    # Skip if already downloaded.
    if target_path.exists():
        return {"success": True, "path": str(target_path), "note": "File already exists, skipped."}

    # Check for partial download to resume.
    part_path = target_path.with_suffix(target_path.suffix + ".part")
    headers: dict[str, str] = {"User-Agent": "Mozilla/5.0 (compatible; LocalAgent/1.0)"}
    existing = part_path.stat().st_size if part_path.exists() else 0
    if existing:
        # Resume from existing bytes.
        headers["Range"] = f"bytes={existing}-"

    async with httpx.AsyncClient(follow_redirects=True, timeout=120) as client:
        async with client.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            # HTTP 206 = Partial Content (server supports Range requests).
            # HTTP 200 = Full content (server doesn't support Range, or no resume).
            mode = "ab" if response.status_code == 206 and existing else "wb"
            total = 0
            with part_path.open(mode) as handle:
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    handle.write(chunk)
                    total += len(chunk)

    # Atomic rename: .part â†’ final (only complete files get the final name).
    part_path.replace(target_path)
    digest = hashlib.sha256(target_path.read_bytes()).hexdigest()
    return {
        "success": True,
        "path": str(target_path),
        "filename": target_name,
        "size_bytes": target_path.stat().st_size,
        "sha256": digest,
    }


@register_tool(
    name="download_check_duplicate",
    description="Check if a file with the same SHA-256 hash already exists in the download directory.",
    parameters=[
        ToolParameter(name="sha256", description="SHA-256 hash to check.", type="string"),
    ],
    risk_level=RiskLevel.LOW,
    category="download",
)
async def download_check_duplicate(sha256: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Check if a file with the same SHA-256 hash already exists.

    WHY CONTENT-BASED DEDUPLICATION?
        Different URLs may serve the same file (mirrors, CDNs).
        By comparing content hashes instead of filenames or URLs,
        we detect true duplicates regardless of their source.

    LEARNING NOTE:
        This is an O(n) scan of all files in the directory.
        For large directories, a hash index (dict of hash â†’ path)
        would be more efficient.
    """
    run_context = _context["run_context"]
    download_dir = Path(run_context.exports_dir)
    for file in download_dir.iterdir():
        if file.is_file():
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if digest == sha256:
                return {"duplicate": True, "existing_path": str(file)}
    return {"duplicate": False}


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Two download tools: download_file and download_check_duplicate.
#   2. Resumable HTTP with Range header for interrupted downloads.
#   3. .part file pattern prevents partial downloads from being mistaken as complete.
#   4. SHA-256 hashing for content-based deduplication.
#   5. Streaming download with 64KB chunks for memory efficiency.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   agentic_loop â†’ LLM selects "download_file" â†’ registry.get("download_file")
#   â†’ httpx stream â†’ .part file â†’ rename â†’ SHA-256 hash.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add download progress tracking (bytes downloaded / total).
#   - Add bandwidth throttling.
#   - Add download queue for multiple files.
#   - Add hash index for faster duplicate checking.
# =============================================================================

