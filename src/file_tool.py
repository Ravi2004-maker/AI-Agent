"""
=============================================================================
file_tool.py — File System Tools (Sandboxed)
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 4 file system tools that let the agent read,
    write, list, and search files on the local filesystem:

    1. file_read: Read file contents (text files up to 10K chars).
    2. file_write: Write content to a file (MEDIUM risk, approval required).
    3. file_list: List directory contents with sizes and dates.
    4. file_search: Search for files by name pattern.

    These tools are ESSENTIAL for general-purpose tasks like:
    - "Write a report about X"
    - "Read my resume and update it"
    - "Find all Python files in this directory"
    - "Save the search results to a file"

    All write operations are validated against the security sandbox
    to prevent writes outside allowed directories.

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers each function.
    - sandbox.py: Validates write paths before file operations.
    - agentic_loop.py: LLM selects these for file-related tasks.
=============================================================================
"""

from __future__ import annotations

import glob
import os
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="file_read",
    description="Read the contents of a file. Returns text for text files (up to 10000 characters) or metadata for binary files. Use to read documents, code, configuration files, etc.",
    parameters=[
        ToolParameter(name="path", description="Absolute or relative path to the file to read.", type="string"),
        ToolParameter(name="max_chars", description="Maximum characters to return for text files (default 10000).", type="integer", required=False, default="10000"),
    ],
    risk_level=RiskLevel.LOW,
    category="file",
)
async def file_read(path: str, max_chars: int = 10000, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Read a file's contents.

    For text files: returns the content (truncated to max_chars).
    For binary files: returns metadata (size, type).
    """
    try:
        file_path = Path(path).resolve()
        if not file_path.exists():
            return {"success": False, "error": f"File not found: {path}"}
        if not file_path.is_file():
            return {"success": False, "error": f"Not a file: {path}"}

        size = file_path.stat().st_size
        modified = datetime.fromtimestamp(file_path.stat().st_mtime, tz=UTC).isoformat()

        # Try reading as text
        try:
            content = file_path.read_text(encoding="utf-8")
            truncated = len(content) > max_chars
            return {
                "success": True,
                "path": str(file_path),
                "content": content[:max_chars],
                "size_bytes": size,
                "modified": modified,
                "truncated": truncated,
                "total_chars": len(content),
                "encoding": "utf-8",
            }
        except UnicodeDecodeError:
            # Binary file — return metadata only
            return {
                "success": True,
                "path": str(file_path),
                "content": f"[Binary file: {file_path.suffix or 'unknown'} format, {size} bytes]",
                "size_bytes": size,
                "modified": modified,
                "is_binary": True,
            }

    except Exception as exc:
        return {"success": False, "error": f"Failed to read file: {exc}"}


@register_tool(
    name="file_write",
    description="Write content to a file. Creates parent directories if needed. Use to save reports, data, code, or any text content.",
    parameters=[
        ToolParameter(name="path", description="Absolute or relative path for the file to write.", type="string"),
        ToolParameter(name="content", description="The text content to write to the file.", type="string"),
        ToolParameter(name="mode", description="Write mode: 'overwrite' (default) or 'append'.", type="string", required=False, default="overwrite"),
    ],
    risk_level=RiskLevel.MEDIUM,
    requires_approval=True,
    category="file",
)
async def file_write(path: str, content: str, mode: str = "overwrite", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Write content to a file, creating parent directories if needed.

    Validates the write path against the security sandbox to prevent
    writes outside allowed directories.
    """
    try:
        file_path = Path(path).resolve()

        # Validate path against sandbox
        sandbox = _context.get("sandbox")
        if sandbox:
            allowed, reason = sandbox.validate_write_path(file_path)
            if not allowed:
                return {"success": False, "error": f"Write blocked by sandbox: {reason}"}

        # Create parent directories
        file_path.parent.mkdir(parents=True, exist_ok=True)

        # Write the content
        if mode == "append":
            with file_path.open("a", encoding="utf-8") as f:
                f.write(content)
        else:
            file_path.write_text(content, encoding="utf-8")

        return {
            "success": True,
            "path": str(file_path),
            "size_bytes": file_path.stat().st_size,
            "mode": mode,
            "chars_written": len(content),
        }

    except Exception as exc:
        return {"success": False, "error": f"Failed to write file: {exc}"}


@register_tool(
    name="file_list",
    description="List the contents of a directory. Returns file names, sizes, and types. Use to explore directory structure.",
    parameters=[
        ToolParameter(name="path", description="Directory path to list (default: current directory).", type="string", required=False, default="."),
        ToolParameter(name="pattern", description="Glob pattern to filter results (e.g., '*.py', '*.txt').", type="string", required=False, default="*"),
        ToolParameter(name="max_items", description="Maximum items to return (default 50).", type="integer", required=False, default="50"),
    ],
    risk_level=RiskLevel.LOW,
    category="file",
)
async def file_list(path: str = ".", pattern: str = "*", max_items: int = 50, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    List directory contents with file metadata.

    Returns a structured list of files and directories with sizes
    and modification times.
    """
    try:
        dir_path = Path(path).resolve()
        if not dir_path.exists():
            return {"success": False, "error": f"Directory not found: {path}"}
        if not dir_path.is_dir():
            return {"success": False, "error": f"Not a directory: {path}"}

        items: list[dict[str, Any]] = []
        for entry in sorted(dir_path.glob(pattern))[:max_items]:
            try:
                stat = entry.stat()
                items.append({
                    "name": entry.name,
                    "type": "directory" if entry.is_dir() else "file",
                    "size_bytes": stat.st_size if entry.is_file() else None,
                    "modified": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
                })
            except (PermissionError, OSError):
                items.append({"name": entry.name, "type": "unknown", "error": "permission denied"})

        return {
            "success": True,
            "path": str(dir_path),
            "items": items,
            "count": len(items),
            "truncated": len(list(dir_path.glob(pattern))) > max_items,
        }

    except Exception as exc:
        return {"success": False, "error": f"Failed to list directory: {exc}"}


@register_tool(
    name="file_search",
    description="Search for files by name pattern recursively. Use to find specific files in a directory tree.",
    parameters=[
        ToolParameter(name="pattern", description="Glob pattern to search for (e.g., '*.py', 'resume*', '*.pdf').", type="string"),
        ToolParameter(name="path", description="Starting directory for search (default: current directory).", type="string", required=False, default="."),
        ToolParameter(name="max_results", description="Maximum results to return (default 20).", type="integer", required=False, default="20"),
    ],
    risk_level=RiskLevel.LOW,
    category="file",
)
async def file_search(pattern: str, path: str = ".", max_results: int = 20, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Recursively search for files matching a glob pattern.
    """
    try:
        dir_path = Path(path).resolve()
        if not dir_path.exists():
            return {"success": False, "error": f"Directory not found: {path}"}

        matches: list[dict[str, Any]] = []
        for match in dir_path.rglob(pattern):
            if len(matches) >= max_results:
                break
            try:
                stat = match.stat()
                matches.append({
                    "path": str(match),
                    "name": match.name,
                    "type": "directory" if match.is_dir() else "file",
                    "size_bytes": stat.st_size if match.is_file() else None,
                    "relative_path": str(match.relative_to(dir_path)),
                })
            except (PermissionError, OSError):
                continue

        return {
            "success": True,
            "pattern": pattern,
            "search_root": str(dir_path),
            "matches": matches,
            "count": len(matches),
        }

    except Exception as exc:
        return {"success": False, "error": f"File search failed: {exc}"}
