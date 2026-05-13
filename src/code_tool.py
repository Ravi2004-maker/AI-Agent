"""
=============================================================================
code_tool.py — Python Code Execution Tool
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 1 code execution tool:

    1. code_execute_python: Execute Python code in a subprocess.

    This is a HIGH-risk tool that requires user approval. It enables
    the agent to:
    - Perform calculations and data analysis
    - Process files (CSV, JSON, text)
    - Generate reports or transform data
    - Test code snippets
    - Any Python-based computation task

SECURITY:
    - Runs in a subprocess (not in the agent's own process)
    - 30-second timeout to prevent infinite loops
    - Requires user approval before execution
    - Output is captured and truncated

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers the function.
    - agentic_loop.py: LLM selects this for computation tasks.
=============================================================================
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="code_execute_python",
    description="Execute Python code and return the output. Use for calculations, data processing, file manipulation, and any computation task. The code runs in a subprocess. REQUIRES USER APPROVAL.",
    parameters=[
        ToolParameter(name="code", description="The Python code to execute.", type="string"),
        ToolParameter(name="timeout", description="Maximum seconds for execution (default 30).", type="integer", required=False, default="30"),
    ],
    risk_level=RiskLevel.HIGH,
    requires_approval=True,
    category="code",
)
async def code_execute_python(code: str, timeout: int = 30, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Execute Python code in a sandboxed subprocess.

    The code is written to a temporary file and executed with Python.
    Output (stdout/stderr) is captured and returned.
    """
    try:
        # Write code to a temp file
        temp_dir = Path(tempfile.gettempdir()) / "agent-code"
        temp_dir.mkdir(exist_ok=True)
        script_path = temp_dir / "script.py"
        script_path.write_text(code, encoding="utf-8")

        # Run in subprocess
        process = await asyncio.create_subprocess_exec(
            "python", str(script_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(temp_dir),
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
                "error": f"Code execution timed out after {timeout} seconds.",
                "code_preview": code[:200],
            }

        stdout = stdout_bytes.decode("utf-8", errors="replace")[:5000]
        stderr = stderr_bytes.decode("utf-8", errors="replace")[:2000]
        exit_code = process.returncode or 0

        return {
            "success": exit_code == 0,
            "exit_code": exit_code,
            "output": stdout,
            "error": stderr if stderr and exit_code != 0 else None,
            "code_preview": code[:300],
        }

    except Exception as exc:
        return {"success": False, "error": f"Code execution failed: {exc}"}
