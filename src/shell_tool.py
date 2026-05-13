"""
=============================================================================
shell_tool.py — Shell Command Execution Tool
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 1 shell execution tool that lets the agent run
    system commands:

    1. shell_execute: Run a shell command and return stdout/stderr.

    This is a HIGH-risk tool that requires user approval. It enables
    the agent to:
    - Install packages (pip install, npm install)
    - Run scripts (python script.py, node app.js)
    - Manage files (copy, move, rename)
    - Query system info (whoami, hostname, uname)
    - Any other system administration task

SECURITY:
    - Validated against sandbox.validate_command() to block dangerous
      commands (rm -rf /, format, shutdown, etc.)
    - 30-second timeout to prevent runaway processes
    - Requires user approval before execution
    - Command and output are logged to the audit trail

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers the function.
    - sandbox.py: Validates commands before execution.
    - agentic_loop.py: LLM selects this for system tasks.
=============================================================================
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="shell_execute",
    description="Execute a shell command and return its output. Use for running scripts, installing packages, querying system info, file management, and any system task. REQUIRES USER APPROVAL.",
    parameters=[
        ToolParameter(name="command", description="The shell command to execute.", type="string"),
        ToolParameter(name="timeout", description="Maximum seconds to wait for completion (default 30).", type="integer", required=False, default="30"),
        ToolParameter(name="cwd", description="Working directory for the command (default: current directory).", type="string", required=False, default=""),
    ],
    risk_level=RiskLevel.HIGH,
    requires_approval=True,
    category="system",
)
async def shell_execute(command: str, timeout: int = 30, cwd: str = "", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Execute a shell command in a subprocess.

    Security:
        - Command is validated against the sandbox blocklist.
        - Hard timeout prevents runaway processes.
        - Requires user approval before execution.
    """
    # Validate command against sandbox
    sandbox = _context.get("sandbox")
    if sandbox:
        allowed, reason = sandbox.validate_command(command)
        if not allowed:
            return {"success": False, "error": f"Command blocked by sandbox: {reason}"}

    # Log to audit trail
    audit_log = _context.get("audit_log")
    if audit_log:
        audit_log.record_command_execution(command, allowed=True, reason="User approved")

    try:
        work_dir = cwd if cwd else None
        process = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=work_dir,
            env={**os.environ},
        )

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            return {
                "success": False,
                "error": f"Command timed out after {timeout} seconds.",
                "command": command,
                "exit_code": -1,
            }

        stdout = stdout_bytes.decode("utf-8", errors="replace")[:5000]
        stderr = stderr_bytes.decode("utf-8", errors="replace")[:2000]
        exit_code = process.returncode or 0

        return {
            "success": exit_code == 0,
            "command": command,
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr if stderr else None,
        }

    except Exception as exc:
        return {"success": False, "error": f"Command execution failed: {exc}", "command": command}
