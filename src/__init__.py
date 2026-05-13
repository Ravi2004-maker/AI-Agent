"""
=============================================================================
tools/__init__.py â€” Tool Registry and Auto-Discovery System
=============================================================================

ROLE IN THE SYSTEM:
    This module is the central catalogue of all tools available to the
    agentic loop. It provides:

    1. ToolRegistry: Stores tool functions and their schemas.
    2. @register_tool: Decorator for registering tools at import time.
    3. auto_discover(): Imports all tool modules to trigger decorators.

    TOOL REGISTRATION FLOW:
        1. Each tool module (browse_tool.py, scrape_tool.py, etc.) uses
           @register_tool to register its functions.
        2. auto_discover() imports all modules in the tools/ package,
           triggering the decorators and populating the registry.
        3. The agentic loop calls registry.get("tool_name") to look up
           tools, and registry.describe_for_llm() to build the prompt.

INTERACTIONS WITH OTHER MODULES:
    - agentic_loop.py: Uses ToolRegistry to look up and execute tools.
    - model_router.py: Uses describe_for_llm() for tool-augmented prompts.
    - workflow_engine.py: Uses ToolRegistry for workflow step execution.
    - All tool modules: Register their functions via @register_tool.

LEARNING NOTES:
    - Decorator pattern: @register_tool wraps the function and registers
      it in the global registry at import time.
    - pkgutil.iter_modules(): Discovers all modules in a package directory.
    - ToolSchema: Pydantic model describing a tool's name, parameters,
      risk level, and approval requirements.
    - Global singleton: One registry shared across the entire application.
=============================================================================
"""



from __future__ import annotations

import importlib
import pkgutil
from typing import Any, Callable, Coroutine

from ..models import RiskLevel, ToolParameter, ToolSchema

# Type alias: an async function that takes any args and returns any result.
# This is the contract for all tool functions in the system.
ToolFunction = Callable[..., Coroutine[Any, Any, Any]]


class ToolRegistry:
    """
    Central catalogue of all tools available to the agentic loop.

    USAGE:
        registry = ToolRegistry()
        registry.register("my_tool", my_fn, description="...", parameters=[...])
        fn = registry.get("my_tool")
        schemas = registry.describe_for_llm()  # For LLM prompt
    """

    def __init__(self) -> None:
        # Maps tool name â†’ async function.
        self._tools: dict[str, ToolFunction] = {}
        # Maps tool name â†’ schema (description, parameters, risk level).
        self._schemas: dict[str, ToolSchema] = {}

    def register(
        self,
        name: str,
        fn: ToolFunction,
        *,
        description: str = "",
        parameters: list[ToolParameter] | None = None,
        risk_level: RiskLevel = RiskLevel.LOW,
        requires_approval: bool = False,
        category: str = "general",
    ) -> None:
        """
        Register a tool function with its schema.

        Args:
            name: Unique tool name (used by the LLM to call the tool).
            fn: The async function to execute.
            description: Human-readable description (shown to the LLM).
            parameters: List of ToolParameter describing the function's args.
            risk_level: LOW/MEDIUM/HIGH/CRITICAL â€” controls approval behavior.
            requires_approval: Whether the approval gate must be cleared.
            category: Grouping label (browser, scraping, file, etc.).
        """
        schema = ToolSchema(
            name=name,
            description=description or fn.__doc__ or "",
            parameters=parameters or [],
            risk_level=risk_level,
            requires_approval=requires_approval,
            category=category,
        )
        self._tools[name] = fn
        self._schemas[name] = schema

    def get(self, name: str) -> ToolFunction | None:
        """Look up a tool function by name. Returns None if not found."""
        return self._tools.get(name)

    def schema(self, name: str) -> ToolSchema | None:
        """Look up a tool's schema by name."""
        return self._schemas.get(name)

    def all_schemas(self) -> list[ToolSchema]:
        """Return all registered tool schemas."""
        return list(self._schemas.values())

    def all_names(self) -> list[str]:
        """Return all registered tool names."""
        return list(self._tools.keys())

    def has(self, name: str) -> bool:
        """Check if a tool is registered."""
        return name in self._tools

    def describe_for_llm(self) -> str:
        """
        Return a compact textual description of all tools for the LLM prompt.

        FORMAT:
            - **tool_name**(param1: type, param2: type?): Description text.
            - **tool_name**(param: type) [REQUIRES USER APPROVAL]: Description.

        The '?' suffix on a parameter type means it's optional.
        The [REQUIRES USER APPROVAL] tag tells the LLM that user confirmation
        is needed before calling this tool.
        """
        lines: list[str] = []
        for schema in self.all_schemas():
            params_desc = ", ".join(
                f"{p.name}: {p.type}{'?' if not p.required else ''}" for p in schema.parameters
            )
            approval = " [REQUIRES USER APPROVAL]" if schema.requires_approval else ""
            lines.append(f"- **{schema.name}**({params_desc}){approval}: {schema.description}")
        return "\n".join(lines)


# Global singleton â€” one registry shared across the entire application.
# All tool modules register into this via @register_tool.
registry = ToolRegistry()


def register_tool(
    name: str | None = None,
    *,
    description: str = "",
    parameters: list[ToolParameter] | None = None,
    risk_level: RiskLevel = RiskLevel.LOW,
    requires_approval: bool = False,
    category: str = "general",
) -> Callable[[ToolFunction], ToolFunction]:
    """
    Decorator to register a tool function in the global registry.

    USAGE:
        @register_tool(
            name="my_tool",
            description="Does something useful.",
            parameters=[ToolParameter(name="arg", description="An argument.", type="string")],
        )
        async def my_tool(arg: str, *, _context: dict) -> dict:
            ...

    LEARNING NOTE:
        This is a "decorator factory" â€” it returns a decorator.
        The outer function (register_tool) captures the metadata,
        and the inner function (decorator) does the actual registration.
        This is a common Python pattern for parameterized decorators.
    """

    def decorator(fn: ToolFunction) -> ToolFunction:
        tool_name = name or fn.__name__
        registry.register(
            tool_name,
            fn,
            description=description,
            parameters=parameters,
            risk_level=risk_level,
            requires_approval=requires_approval,
            category=category,
        )
        return fn

    return decorator


def auto_discover() -> None:
    """
    Import all modules in the tools/ package to trigger @register_tool decorators.

    HOW IT WORKS:
        1. Import the 'agent.tools' package.
        2. Use pkgutil.iter_modules() to find all submodules.
        3. Import each submodule (skip private ones starting with _).
        4. Importing triggers the @register_tool decorators, which
           register the tools in the global registry.

    LEARNING NOTE:
        pkgutil.iter_modules() is Python's built-in mechanism for
        discovering modules in a package directory. It works without
        needing to hardcode module names â€” new tool modules are
        automatically discovered when added to the tools/ directory.
    """
    package = importlib.import_module("agent.tools")
    for _importer, modname, _ispkg in pkgutil.iter_modules(package.__path__):
        # Skip private modules (e.g., __pycache__, _internal).
        if modname.startswith("_"):
            continue
        importlib.import_module(f"agent.tools.{modname}")


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. ToolRegistry stores tool functions and their schemas in two dicts.
#   2. @register_tool is a decorator factory that registers tools at import time.
#   3. auto_discover() uses pkgutil to import all tool modules automatically.
#   4. describe_for_llm() generates a compact tool listing for the LLM prompt.
#   5. Global singleton registry â€” one instance shared across the application.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   agentic_loop.py â†’ registry.get(tool_name) â†’ tool_fn(**args, _context=ctx)
#   model_router.py â†’ registry.describe_for_llm() â†’ injected into prompt
#   workflow_engine.py â†’ registry.get(step.tool) â†’ execute workflow step
#
# IMPROVEMENT SUGGESTIONS:
#   - Add tool versioning for backward compatibility.
#   - Add tool categories for grouped LLM prompts.
#   - Add tool usage statistics (call count, success rate).
#   - Consider async-safe registration for dynamic tool loading.
# =============================================================================

