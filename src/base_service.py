"""
=============================================================================
base_service.py â€” Abstract Base Class for Task Services
=============================================================================

ROLE IN THE SYSTEM:
    This module defines the Template Method pattern for all task services.
    Every service (scraping, video download, form filling, etc.) inherits
    from BaseTaskService and implements execute_steps(). The base class
    enforces a consistent lifecycle:

        pre_execute  â†’  execute_steps  â†’  post_execute
                            â†“ (on error)
                        on_error  â†’  cleanup

    This ensures every service:
    - Gets proper logging at start/end.
    - Has a hook for input validation (pre_execute).
    - Has a hook for result enrichment (post_execute).
    - Handles errors uniformly (on_error).
    - Always releases resources (cleanup in finally).

INTERACTIONS WITH OTHER MODULES:
    - All service modules (scrape_tools, video_tools, form_tools, etc.)
      inherit from this class.
    - SafeExecutionContext from error_handling.py tracks partial failures.
    - RunLogger records lifecycle events.

LEARNING NOTES:
    - Template Method: A behavioral design pattern where a base class
      defines the skeleton of an algorithm, and subclasses fill in the
      specific steps. The "skeleton" here is run().
    - abc.ABC: Python's Abstract Base Class mechanism. Abstract methods
      MUST be implemented by subclasses â€” instantiating a subclass
      without implementing execute_steps() raises TypeError.
    - The 'finally' block guarantees cleanup runs even on unhandled
      exceptions â€” critical for releasing browser contexts, file handles, etc.
=============================================================================
"""



from __future__ import annotations

import abc
from typing import Any

from .error_handling import SafeExecutionContext
from .models import EventLevel, RunContext, TaskRequest
from .run_logger import RunLogger


class BaseTaskService(abc.ABC):
    """
    Every task service inherits from this.

    Lifecycle:
        pre_execute  ->  execute_steps  ->  post_execute
                              | (on error)
                          on_error  ->  cleanup

    DESIGN PATTERN: Template Method
        run() is the template method â€” it defines the execution skeleton.
        Subclasses override the hook methods (pre_execute, execute_steps,
        post_execute, on_error, cleanup) to customize behavior.
        Callers never override run() itself.
    """

    # Each subclass sets this to a unique name (e.g., "scrape", "video").
    # Used as a prefix for all log events from this service.
    service_name: str = "base"

    def __init__(self, logger: RunLogger) -> None:
        self.logger = logger
        # SafeExecutionContext tracks errors across multiple steps within
        # a service, enabling partial-success reporting.
        self._execution_context = SafeExecutionContext()

    # ------------------------------------------------------------------
    # Lifecycle hooks -- override in subclasses
    # ------------------------------------------------------------------

    async def pre_execute(self, context: RunContext, task: TaskRequest) -> None:
        """
        Runs before the main work. Use for input validation and resource acquisition.

        EXAMPLE: Browser service might launch the browser here.
        Scraping service might validate URLs here.

        Default: no-op (subclasses override as needed).
        """

    async def post_execute(self, context: RunContext, task: TaskRequest, result: dict[str, Any]) -> dict[str, Any]:
        """
        Runs after successful execution. Use to transform or enrich the result.

        EXAMPLE: Add summary statistics, register additional artifacts.

        Default: returns result unchanged.
        """
        return result

    async def on_error(self, context: RunContext, task: TaskRequest, error: Exception) -> None:
        """
        Runs when execute_steps raises an exception. Use for error logging,
        notifications, or partial recovery.

        NOTE: After on_error() completes, the exception is re-raised to the caller.
        on_error() cannot suppress the exception â€” it can only observe/clean up.

        Default: logs the error at ERROR level.
        """
        self.logger.event(
            f"{self.service_name}.error",
            f"Service error: {error}",
            level=EventLevel.ERROR,
            error_type=type(error).__name__,
            error_message=str(error),
        )

    async def cleanup(self, context: RunContext, task: TaskRequest) -> None:
        """
        Always runs regardless of success/failure (called from 'finally').
        Use to release resources: close browser contexts, file handles, etc.

        GUARANTEE: This is the only hook that is ALWAYS called, even if
        pre_execute or execute_steps raises an exception.
        """

    # ------------------------------------------------------------------
    # Template method
    # ------------------------------------------------------------------

    @abc.abstractmethod
    async def execute_steps(self, context: RunContext, task: TaskRequest) -> dict[str, Any]:
        """
        The main body of work. Subclasses MUST implement this.

        This is the only abstract method â€” it's the "variable part" of the
        template method pattern. All other hooks have default (no-op) implementations.

        Returns:
            Dict with service-specific results (record count, paths, etc.).
        """

    async def run(self, context: RunContext, task: TaskRequest) -> dict[str, Any]:
        """
        Orchestrates the full lifecycle. Callers should use `await service.run(ctx, task)`.

        TEMPLATE METHOD â€” do NOT override this in subclasses. Override the
        individual hooks (pre_execute, execute_steps, post_execute, on_error,
        cleanup) instead.

        FLOW:
            1. Log lifecycle start.
            2. pre_execute() â€” validate inputs, acquire resources.
            3. execute_steps() â€” the main work (abstract, must be implemented).
            4. post_execute() â€” enrich/transform the result.
            5. Log lifecycle complete.
            6. [On error] on_error() â€” log and observe, then re-raise.
            7. [Always] cleanup() â€” release resources.
            8. [If partial errors] Log warning with error summary.
        """
        self.logger.event(
            f"{self.service_name}.lifecycle.start",
            f"Starting {self.service_name} service.",
        )
        try:
            await self.pre_execute(context, task)
            result = await self.execute_steps(context, task)
            result = await self.post_execute(context, task, result)
            self.logger.event(
                f"{self.service_name}.lifecycle.complete",
                f"{self.service_name} service finished successfully.",
            )
            return result
        except Exception as exc:
            # on_error is an observation hook, not a recovery hook.
            # The exception is always re-raised after on_error completes.
            await self.on_error(context, task, exc)
            raise
        finally:
            # 'finally' guarantees cleanup runs even on unhandled exceptions.
            # This is critical for releasing browser contexts, file handles, etc.
            await self.cleanup(context, task)
            # If SafeExecutionContext recorded any partial errors during
            # execute_steps(), log a warning so operators know some steps failed.
            if self._execution_context.errors:
                self.logger.event(
                    f"{self.service_name}.lifecycle.partial_errors",
                    "Some steps had errors.",
                    level=EventLevel.WARNING,
                    summary=self._execution_context.summary,
                )


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Template Method pattern: base class defines the skeleton (run()),
#      subclasses fill in the steps (execute_steps()).
#   2. Five lifecycle hooks: pre_execute, execute_steps, post_execute,
#      on_error, cleanup â€” each with a clear responsibility.
#   3. 'finally' block guarantees cleanup runs even on exceptions.
#   4. abc.ABC + @abstractmethod enforces that subclasses implement execute_steps().
#   5. SafeExecutionContext tracks partial failures across multi-step services.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   ScrapingService, VideoDownloadService, FormAutomationService all inherit
#   from BaseTaskService. The orchestrator calls service.run() which triggers
#   the full lifecycle automatically.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add timeout support at the lifecycle level (not just per-step).
#   - Add retry support for the entire execute_steps() (not just individual tools).
#   - Add progress reporting hooks (e.g., step 2/5 completed).
#   - Consider adding a pre_execute validation return to abort early.
# =============================================================================

