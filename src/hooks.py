"""
=============================================================================
hooks.py â€” Lifecycle Event Hook System (Chain of Responsibility)
=============================================================================

ROLE IN THE SYSTEM:
    This module implements a priority-ordered event hook system that allows
    plugins and subsystems to react to lifecycle events WITHOUT modifying
    core code. It's the primary extensibility mechanism in the agent.

    The orchestrator fires hooks at key moments (before_run, after_run,
    on_error, etc.), and any registered hook function is called in
    priority order.

ARCHITECTURE PATTERN:
    This is the "Chain of Responsibility" + "Observer" pattern combined:
    - Chain of Responsibility: hooks execute in priority order, each
      getting a chance to react (or modify state).
    - Observer: hooks are notified of events without the emitter knowing
      who's listening (loose coupling).

    It's also similar to Django signals, Node.js EventEmitter, and
    WordPress actions/filters â€” a proven extensibility pattern.

INTERACTIONS WITH OTHER MODULES:
    - orchestrator.py: Fires hooks at lifecycle events.
    - plugin_manager.py: Registers plugin hooks on startup.
    - runtime.py: Creates the global hooks singleton.
    - cli.py: Lists registered hooks via `hooks-list` command.

LEARNING NOTES:
    - Hooks are async (Coroutine) to support non-blocking operations like
      HTTP calls or database queries within hooks.
    - Priority ordering (lower = first) lets plugins control execution order.
    - Errors in hooks are caught and returned as results, not propagated â€”
      a single broken hook shouldn't crash the entire system.
=============================================================================
"""



from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any, Callable, Coroutine

# Type alias for hook functions: async functions that accept keyword arguments
# and return any value. Using Callable[..., Coroutine] is more precise than
# just Callable because it explicitly requires async functions.
HookFunction = Callable[..., Coroutine[Any, Any, Any]]


# =========================================================================
# Supported Hook Events
# =========================================================================
# These are ALL the lifecycle points where hooks can be registered.
# Each event name is self-descriptive:
#
#   before_run / after_run:    Wrapping the entire task execution.
#   before_step / after_step:  Wrapping a single execution step.
#   on_error:                  When an error occurs during execution.
#   on_approval_requested:     When the agent asks for human approval.
#   on_approval_resolved:      When the human responds (approve/reject).
#   on_tool_call / on_tool_result: Before/after a tool is executed.
#   on_plan_created:           When the planner generates an execution plan.
#   on_run_status_change:      When the run's status transitions.
#   on_artifact_created:       When a new artifact is produced.
#
# WHY A CONSTANT LIST?
#   Defining valid events here prevents typos and provides a single
#   source of truth for what events exist. The register() method
#   validates against this list.

HOOK_EVENTS = [
    "before_run",
    "after_run",
    "before_step",
    "after_step",
    "on_error",
    "on_approval_requested",
    "on_approval_resolved",
    "on_tool_call",
    "on_tool_result",
    "on_plan_created",
    "on_run_status_change",
    "on_artifact_created",
]


class HookRegistry:
    """
    Central registry for event hooks with priority-ordered execution.

    USAGE:
        # Register a hook
        hooks.register("before_run", my_hook_fn, name="logging", priority=50)

        # Fire all hooks for an event
        results = await hooks.fire("before_run", run_id="run_abc", task=task)

        # Use the decorator (preferred)
        @on_hook("after_run", priority=10)
        async def log_completion(**kwargs):
            print("Run completed!")

    DESIGN:
        Each event maps to a sorted list of (priority, name, function) tuples.
        Lower priority values execute first. This allows plugins to control
        their execution order (e.g., logging at priority 100, validation at 10).
    """

    def __init__(self) -> None:
        # defaultdict(list) automatically creates an empty list for new keys.
        # This avoids KeyError checks when registering hooks for events
        # that haven't been seen before.
        self._hooks: dict[str, list[tuple[int, str, HookFunction]]] = defaultdict(list)

    def register(
        self,
        event: str,
        fn: HookFunction,
        *,
        name: str = "",
        priority: int = 100,
    ) -> None:
        """
        Register a hook function for a lifecycle event.

        Args:
            event: The event to listen for (must be in HOOK_EVENTS).
            fn: The async function to call when the event fires.
            name: Human-readable name for debugging (defaults to function name).
            priority: Execution order â€” lower values run first. Default 100.

        Raises:
            ValueError: If the event name is not in HOOK_EVENTS.

        PRIORITY CONVENTION:
            0-49:   Security/validation hooks (must run first)
            50-99:  Core system hooks (logging, metrics)
            100+:   Plugin hooks (user-extensible)
        """
        if event not in HOOK_EVENTS:
            raise ValueError(f"Unknown hook event: {event}. Must be one of: {HOOK_EVENTS}")
        hook_name = name or fn.__name__
        self._hooks[event].append((priority, hook_name, fn))
        # Re-sort after each insertion to maintain priority order.
        # This is O(n log n) but n is small (typically < 10 hooks per event).
        self._hooks[event].sort(key=lambda x: x[0])

    def unregister(self, event: str, name: str) -> bool:
        """
        Remove a hook by name.

        Args:
            event: The event the hook is registered on.
            name: The name of the hook to remove.

        Returns:
            True if the hook was found and removed, False otherwise.
        """
        if event not in self._hooks:
            return False
        original = len(self._hooks[event])
        # Filter out the hook with the matching name.
        # List comprehension creates a new list without the removed hook.
        self._hooks[event] = [(p, n, fn) for p, n, fn in self._hooks[event] if n != name]
        return len(self._hooks[event]) < original

    async def fire(self, event: str, **kwargs: Any) -> list[Any]:
        """
        Fire all registered hooks for an event, in priority order.

        ERROR HANDLING:
            If a hook raises an exception, it's caught and returned as a
            result dict (not re-raised). This prevents one broken hook
            from crashing the entire event chain. The error is still
            visible in the results for debugging.

        Args:
            event: The event to fire.
            **kwargs: Event-specific data passed to each hook.

        Returns:
            A list of results from each hook. Errors are dicts like
            {"hook": "name", "error": "message"}.
        """
        results: list[Any] = []
        for _priority, name, fn in self._hooks.get(event, []):
            try:
                result = await fn(**kwargs)
                results.append(result)
            except Exception as exc:
                # Catch but don't swallow â€” include in results for visibility.
                results.append({"hook": name, "error": str(exc)})
        return results

    def list_hooks(self, event: str | None = None) -> list[dict[str, Any]]:
        """
        List all registered hooks, optionally filtered by event.

        Args:
            event: If provided, only list hooks for this event.
                   If None, list all hooks for all events.

        Returns:
            List of dicts with event, name, priority, and function info.
        """
        result: list[dict[str, Any]] = []
        events = [event] if event else HOOK_EVENTS
        for ev in events:
            for priority, name, fn in self._hooks.get(ev, []):
                result.append({
                    "event": ev,
                    "name": name,
                    "priority": priority,
                    # Include the fully-qualified function name for debugging.
                    "function": f"{fn.__module__}.{fn.__qualname__}" if hasattr(fn, "__module__") else str(fn),
                })
        return result

    def clear(self, event: str | None = None) -> None:
        """
        Remove all hooks, or all hooks for a specific event.

        Args:
            event: If provided, only clear hooks for this event.
                   If None, clear ALL hooks from ALL events.
        """
        if event:
            self._hooks.pop(event, None)
        else:
            self._hooks.clear()


# =========================================================================
# Global Singleton
# =========================================================================
# A single HookRegistry instance shared across the entire system.
# This is the "service locator" pattern â€” any module can import `hooks`
# and register/fire events without dependency injection.
#
# TRADE-OFF:
#   Global singletons are simple but create hidden coupling. For a
#   single-agent system, this is fine. For a multi-agent system, you'd
#   want per-agent registries injected via constructors.

hooks = HookRegistry()


def on_hook(
    event: str,
    *,
    name: str = "",
    priority: int = 100,
) -> Callable[[HookFunction], HookFunction]:
    """
    Decorator to register a function as a hook for a lifecycle event.

    USAGE:
        @on_hook("before_run", priority=10)
        async def validate_before_run(**kwargs):
            # This runs before every task execution
            ...

        @on_hook("on_error", name="error_reporter")
        async def report_error(**kwargs):
            # This runs whenever an error occurs
            ...

    Args:
        event: The lifecycle event to listen for.
        name: Human-readable name (defaults to function name).
        priority: Execution order (lower = earlier).

    Returns:
        A decorator that registers the function and returns it unchanged.
    """
    def decorator(fn: HookFunction) -> HookFunction:
        hooks.register(event, fn, name=name or fn.__name__, priority=priority)
        return fn

    return decorator


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. The hook system is the primary extensibility mechanism â€” plugins
#      add behavior by registering hooks, not by modifying core code.
#   2. Priority ordering lets plugins control execution sequence.
#   3. Error isolation: one broken hook doesn't crash the chain.
#   4. The @on_hook decorator provides a clean, declarative API.
#   5. Global singleton (hooks) is pragmatic for a single-agent system.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   orchestrator.py fires hooks â†’ hooks.py dispatches to registered
#   listeners â†’ plugin_manager.py registers plugin hooks at startup.
#   This creates a clean separation: core logic doesn't know about
#   plugins, and plugins don't modify core logic.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add hook return value processing (e.g., a hook can cancel the event).
#   - Add async timeout per hook to prevent slow hooks from blocking.
#   - Consider making hooks non-global for multi-agent scenarios.
#   - Add a "once" flag for one-shot hooks that auto-unregister.
# =============================================================================

