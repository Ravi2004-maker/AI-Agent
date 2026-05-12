"""
=============================================================================
orchestrator.py — Central Task Dispatcher with Lifecycle Management
=============================================================================

ROLE IN THE SYSTEM:
    This module is the CENTRAL DISPATCHER — the "brain" that decides
    how to execute each task and manages the full lifecycle:

    1. VALIDATE: Check inputs against the security sandbox.
    2. CONTEXTUALIZE: Build a RunContext with directories and metadata.
    3. PERSIST: Create database records for the run.
    4. PLAN: Generate an execution plan via the planner.
    5. DISPATCH: Route to the appropriate handler:
       - FormAutomationService for form tasks
       - VideoDownloadService for video download tasks
       - ScrapingService for web scraping tasks
       - WorkflowEngine for workflow tasks
       - AgenticLoop for everything else (the LLM figures it out)
    6. LIFECYCLE: Fire hooks before/after, track metrics, handle errors.

    This is the ONLY entry point for task execution — all paths go
    through the orchestrator.

INTERACTIONS WITH OTHER MODULES:
    - cli.py: Calls orchestrator.execute(task) for every command.
    - runtime.py: Provides all subsystems to the orchestrator.
    - agentic_loop.py: Dispatched to for general/complex tasks.
    - form_tools.py, video_tools.py, scrape_tools.py: Dispatched to
      for specialized tasks.
    - workflow_engine.py: Dispatched to for workflow tasks.
    - hooks.py: Fires lifecycle events.
    - sandbox.py: Validates inputs before execution.
    - metrics.py: Tracks run and tool metrics.

LEARNING NOTES:
    - The orchestrator pattern centralizes cross-cutting concerns
      (security, logging, metrics, hooks) so individual services
      don't need to implement them.
    - Error handling distinguishes between approval rejection (expected)
      and unexpected failures (bugs).
=============================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .agentic_loop import AgenticLoop, ClarificationCallback
from .approval import ApprovalRejectedError, ApprovalTimeoutError
from .browser import BrowserManager
from .config import AgentSettings
from .context_builder import build_run_context
from .form_tools import FormAutomationService
from .hooks import hooks
from .models import AgentStep, EventLevel, RunContext, RunStatus, TaskKind, TaskRequest
from .run_logger import RunLogger
from .runtime import AgentRuntime
from .scrape_tools import ScrapingService
from .tools import registry as tool_registry
from .video_tools import VideoDownloadService
from .workflow_engine import WorkflowEngine


class AgentOrchestrator:
    """
    Central dispatcher with hooks, metrics, and sandbox integration.

    USAGE:
        runtime = AgentRuntime()
        orchestrator = AgentOrchestrator(runtime)
        result = await orchestrator.execute(task_request)

    LIFECYCLE:
        1. Validate inputs (sandbox)
        2. Build context (directories, run ID)
        3. Create DB records
        4. Fire before_run hook
        5. Build execution plan
        6. Dispatch to handler
        7. Update status (succeeded/rejected/failed)
        8. Fire after_run hook
        9. Finish metrics
    """

    def __init__(self, runtime: AgentRuntime):
        """
        Initialize with all subsystems from the runtime.

        Args:
            runtime: The AgentRuntime instance providing all subsystems.
        """
        self.runtime = runtime
        self.settings: AgentSettings = runtime.settings

    async def execute(
        self,
        task: TaskRequest,
        *,
        clarification_callback: ClarificationCallback | None = None,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """
        Execute a task — the main entry point for all task processing.

        This method orchestrates the entire lifecycle of a task run,
        from validation to completion, with full observability.

        Args:
            task: The TaskRequest to execute.

        Returns:
            A dict with run_id, status, result (or error), and metrics.

        ERROR HANDLING:
            - ApprovalRejectedError/ApprovalTimeoutError → status "rejected"
            - Any other exception → status "failed", re-raised
            - Success → status "succeeded"
        """
        # -------------------------------------------------------------------------
        # Step 1: Input Validation (Security Sandbox)
        # -------------------------------------------------------------------------
        # Validate prompt and URL BEFORE creating any resources.
        # This is the "fail fast" principle — reject bad inputs immediately.
        if task.prompt:
            valid, reason = self.runtime.sandbox.validate_prompt(task.prompt)
            if not valid:
                return {"status": "rejected", "error": f"Prompt validation failed: {reason}"}
        if task.url:
            valid, reason = self.runtime.sandbox.validate_url(task.url)
            if not valid:
                return {"status": "rejected", "error": f"URL validation failed: {reason}"}

        # -------------------------------------------------------------------------
        # Step 2: Build Run Context
        # -------------------------------------------------------------------------
        # Creates a RunContext with a unique run ID and all required directories.
        context = build_run_context(self.settings, task)
        logger = self.runtime.build_logger(Path(context.run_dir))

        # -------------------------------------------------------------------------
        # Step 3: Persist Initial Records
        # -------------------------------------------------------------------------
        # Create the run in the database and set status to RUNNING.
        self.runtime.repository.create_run(context)
        self.runtime.repository.update_run_status(context, RunStatus.RUNNING)
        logger.event("run.created", "Created run context.", run_id=context.run_id, task_kind=task.kind.value)

        # -------------------------------------------------------------------------
        # Step 4: Start Metrics Tracking
        # -------------------------------------------------------------------------
        run_metrics = self.runtime.metrics.start_run(context.run_id, task.kind.value)

        # -------------------------------------------------------------------------
        # Step 5: Fire Lifecycle Hooks
        # -------------------------------------------------------------------------
        # Plugins can react to run start (e.g., send notifications, start monitoring).
        await hooks.fire("before_run", run_context=context, task=task)

        # -------------------------------------------------------------------------
        # Step 6: Build Execution Plan
        # -------------------------------------------------------------------------
        # The planner generates a step-by-step plan for the task.
        plan = await self.runtime.planner.build_plan(task)
        logger.event("plan.ready", "Execution plan created.", rationale=plan.rationale, steps=[s.name for s in plan.steps])
        await hooks.fire("on_plan_created", plan=plan, run_context=context)

        # -------------------------------------------------------------------------
        # Step 7: Dispatch to Handler
        # -------------------------------------------------------------------------
        # Route to the appropriate service based on task kind.
        try:
            if task.kind == TaskKind.FORM_AUTOMATION:
                result = await self._run_form(context, task, logger)
            elif task.kind == TaskKind.VIDEO_DOWNLOAD:
                result = await self._run_video(context, task, logger)
            elif task.kind == TaskKind.SCRAPING:
                result = await self._run_scrape(context, task, logger)
            elif task.kind == TaskKind.WORKFLOW:
                result = await self._run_workflow(context, task, logger)
            else:
                # GENERAL, JOB_APPLICATION, RESEARCH, and all other kinds
                # go through the agentic loop. This is the "fallback to
                # intelligence" pattern.
                result = await self._run_agentic(
                    context, task, logger,
                    clarification_callback=clarification_callback,
                    progress_callback=progress_callback,
                )

            # -------------------------------------------------------------------------
            # Step 8a: Success Path
            # -------------------------------------------------------------------------
            self.runtime.repository.update_run_status(context, RunStatus.SUCCEEDED)
            logger.event("run.completed", "Run finished successfully.")
            await hooks.fire("on_run_status_change", run_context=context, status="succeeded")
            await hooks.fire("after_run", run_context=context, result=result, status="succeeded")

            # Save run summary to persistent memory for cross-run learning.
            try:
                self.runtime.memory.save_run_summary(
                    run_id=context.run_id,
                    task_prompt=task.prompt or "",
                    task_kind=task.kind.value,
                    status="completed",
                    final_answer=result.get("final_answer"),
                    steps_taken=result.get("steps_taken", 0),
                    url=task.url,
                    plan=result.get("plan"),
                )
            except Exception:
                pass  # Memory save is non-critical

            metrics_summary = self.runtime.metrics.finish_run()
            return {"run_id": context.run_id, "status": RunStatus.SUCCEEDED.value, "result": result, "metrics": metrics_summary}

        except (ApprovalRejectedError, ApprovalTimeoutError) as exc:
            # -------------------------------------------------------------------------
            # Step 8b: Approval Rejection (Expected)
            # -------------------------------------------------------------------------
            # The user explicitly rejected an action or the approval timed out.
            # This is NOT a bug — it's the user exercising control.
            self.runtime.repository.update_run_status(context, RunStatus.REJECTED)
            logger.event("run.rejected", str(exc))
            await hooks.fire("on_run_status_change", run_context=context, status="rejected")
            await hooks.fire("after_run", run_context=context, result=None, status="rejected")
            self.runtime.metrics.finish_run()
            return {"run_id": context.run_id, "status": RunStatus.REJECTED.value, "error": str(exc)}

        except Exception as exc:
            # -------------------------------------------------------------------------
            # Step 8c: Unexpected Failure
            # -------------------------------------------------------------------------
            # An unexpected error occurred. Log it, update status, fire hooks,
            # and RE-RAISE so the CLI can display the error.
            self.runtime.repository.update_run_status(context, RunStatus.FAILED)
            logger.event("run.failed", "Run failed.", level=EventLevel.ERROR, error=str(exc))
            await hooks.fire("on_error", run_context=context, error=exc)
            await hooks.fire("after_run", run_context=context, result=None, status="failed")
            self.runtime.metrics.finish_run()
            raise

    # ------------------------------------------------------------------
    # Direct-dispatch services (backward compatible)
    # ------------------------------------------------------------------
    # These methods create the appropriate service and execute it.
    # Each service is specialized for a specific task type.

    async def _run_form(self, context: RunContext, task: TaskRequest, logger: RunLogger) -> dict[str, Any]:
        """
        Execute a form automation task.

        Creates a FormAutomationService with its own browser manager
        and dispatches to submit_bulk() for batch form filling.
        """
        browser_manager = BrowserManager(self.settings, logger, Path(context.network_dir))
        service = FormAutomationService(
            browser_manager=browser_manager,
            artifact_store=self.runtime.artifact_store,
            logger=logger,
            approval_gate=self.runtime.approval_gate,
            profile_memory=self.runtime.profile_memory,
        )
        return await service.submit_bulk(context, task)

    async def _run_video(self, context: RunContext, task: TaskRequest, logger: RunLogger) -> dict[str, Any]:
        """
        Execute a video download task.

        Creates a VideoDownloadService with its own browser manager
        and dispatches to fetch() for media extraction and download.
        """
        browser_manager = BrowserManager(self.settings, logger, Path(context.network_dir))
        service = VideoDownloadService(browser_manager, self.runtime.artifact_store, logger)
        return await service.fetch(context, task)

    async def _run_scrape(self, context: RunContext, task: TaskRequest, logger: RunLogger) -> dict[str, Any]:
        """
        Execute a web scraping task.

        Creates a ScrapingService (no browser needed — uses httpx)
        and dispatches to run() for URL discovery and data extraction.
        """
        service = ScrapingService(self.runtime.artifact_store, logger)
        return await service.run(context, task)

    # ------------------------------------------------------------------
    # Workflow engine
    # ------------------------------------------------------------------

    async def _run_workflow(self, context: RunContext, task: TaskRequest, logger: RunLogger) -> dict[str, Any]:
        """
        Execute a YAML-defined workflow.

        Loads the workflow from a file or inline definition, then
        executes each step sequentially using the tool registry.
        """
        engine = WorkflowEngine(tool_registry, logger, self.runtime.approval_gate)
        workflow_path = task.metadata.get("workflow_path")
        if workflow_path:
            steps = engine.load_workflow(Path(workflow_path))
        else:
            steps = engine.parse_workflow(task.metadata.get("workflow", {}))
        tool_context = self._build_tool_context(context, logger)
        return await engine.execute(steps, context, task, tool_context=tool_context)

    # ------------------------------------------------------------------
    # Agentic loop
    # ------------------------------------------------------------------

    async def _run_agentic(
        self,
        context: RunContext,
        task: TaskRequest,
        logger: RunLogger,
        *,
        clarification_callback: ClarificationCallback | None = None,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """
        Execute a task using the intelligent agentic (ReAct) loop.

        This is the "intelligent" execution path — the LLM decides
        which tools to call and in what order. Supports mid-execution
        clarification questions and real-time progress callbacks.
        """
        loop = AgenticLoop(
            model_router=self.runtime.model_router,
            tool_registry=tool_registry,
            logger=logger,
            approval_gate=self.runtime.approval_gate,
            memory_store=self.runtime.memory,
        )
        # Build the objective string from the task.
        objective = task.prompt or f"Execute {task.kind.value} task"
        if task.url:
            objective += f" on {task.url}"

        tool_context = self._build_tool_context(context, logger)
        browser_manager = tool_context["browser_manager"]

        # Launch browser and run the loop within the browser context.
        async with browser_manager.launch() as browser_ctx:
            tool_context["browser_context"] = browser_ctx
            memory = await loop.run(
                objective=objective,
                run_context=context,
                task=task,
                tool_context=tool_context,
                max_steps=task.max_steps,
                clarification_callback=clarification_callback,
                progress_callback=progress_callback,
            )

        return {
            "status": memory.status,
            "steps_taken": len(memory.steps),
            "final_answer": memory.final_answer,
            "plan": memory.plan,
            "clarifications_asked": memory.clarifications_asked,
        }

    def _build_tool_context(self, context: RunContext, logger: RunLogger) -> dict[str, Any]:
        """
        Build the context dict that tools receive as _context.

        This is the "dependency injection" for tools — each tool gets
        access to the subsystems it needs through this dict.

        Args:
            context: The current run context.
            logger: The run logger.

        Returns:
            A dict with all tool-accessible subsystems.
        """
        from .browser import BrowserManager
        browser_manager = BrowserManager(self.settings, logger, Path(context.network_dir))
        return {
            "run_context": context,
            "model_router": self.runtime.model_router,
            "settings": self.settings,
            "agent_home": str(self.settings.agent_home),
            "logger": logger,
            "sandbox": self.runtime.sandbox,
            "audit_log": self.runtime.audit_log,
            "metrics": self.runtime.metrics.current,
            "browser_manager": browser_manager,
            "artifact_store": self.runtime.artifact_store,
        }


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. The orchestrator is the central dispatcher — ALL task execution
#      goes through this single entry point.
#   2. Cross-cutting concerns (security, logging, metrics, hooks) are
#      handled here, not in individual services.
#   3. Task routing is based on TaskKind: specialized handlers for
#      known types, agentic loop for everything else.
#   4. Error handling distinguishes expected (rejection) from unexpected
#      (bugs) failures.
#   5. The tool_context dict is the "dependency injection" mechanism
#      for tools — they get access to subsystems through it.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   cli.py → AgentOrchestrator.execute(task) → dispatches to:
#   - FormAutomationService (form tasks)
#   - VideoDownloadService (video tasks)
#   - ScrapingService (scrape tasks)
#   - WorkflowEngine (workflow tasks)
#   - AgenticLoop (everything else)
#
# IMPROVEMENT SUGGESTIONS:
#   - Add parallel execution for independent steps.
#   - Add progress callbacks for long-running tasks.
#   - Consider moving browser lifecycle management to runtime.
#   - Add retry logic for transient failures in specialized services.
# =============================================================================
