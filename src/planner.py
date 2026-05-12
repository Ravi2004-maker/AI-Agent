"""
=============================================================================
planner.py — Task Planning and Step Template Generation
=============================================================================

ROLE IN THE SYSTEM:
    This module generates ExecutionPlan objects for each task. It:
    1. Classifies the task kind (via LLM or heuristic).
    2. Selects a step template for that kind.
    3. Returns a complete plan with rationale.

    The planner is the "strategist" — it decides WHAT to do, while
    the orchestrator decides HOW to do it (dispatch to which service).

INTERACTIONS WITH OTHER MODULES:
    - orchestrator.py: Calls build_plan() before dispatching.
    - model_router.py: Calls plan_task() for LLM-based classification.
    - models.py: Uses ExecutionPlan, ExecutionStep, TaskKind.

LEARNING NOTES:
    - For GENERAL tasks, the planner keeps the kind as GENERAL so the
      agentic loop handles it (the LLM decides what tools to use).
    - For specialized tasks, the planner may reclassify based on the
      prompt (e.g., "download videos" → VIDEO_DOWNLOAD).
    - Step templates define the EXPECTED workflow, but the agentic
      loop may deviate from them.
=============================================================================
"""

from __future__ import annotations

import json

from .model_router import ModelRouter
from .models import ExecutionPlan, ExecutionStep, RiskLevel, TaskKind, TaskRequest


class TaskPlanner:
    """
    Generates execution plans for tasks.

    USAGE:
        planner = TaskPlanner(model_router)
        plan = await planner.build_plan(task_request)
        for step in plan.steps:
            print(f"{step.name}: {step.description}")

    DESIGN:
        The planner uses a two-phase approach:
        1. Classification: Determine the task kind (LLM or heuristic).
        2. Template Selection: Choose a pre-defined step template.

        This hybrid approach balances intelligence (LLM classification)
        with reliability (pre-defined templates).
    """

    def __init__(self, model_router: ModelRouter):
        """
        Args:
            model_router: For LLM-based task classification.
        """
        self.model_router = model_router

    async def build_plan(self, task: TaskRequest) -> ExecutionPlan:
        """
        Build an execution plan for a task.

        CLASSIFICATION LOGIC:
            - If kind == GENERAL and prompt exists: Use LLM to classify,
              but KEEP kind as GENERAL so the agentic loop handles it.
              The LLM classification is used only for the rationale.
            - If kind is set by a specific sub-command (e.g., `video fetch`):
              Use LLM to possibly reclassify, but respect the sub-command.
            - If LLM fails: Fall back to heuristic routing.

        Args:
            task: The TaskRequest to plan for.

        Returns:
            An ExecutionPlan with rationale and steps.
        """
        rationale = "Planned from explicit command input."

        # For the "run" command (kind=GENERAL), always use agentic loop.
        # Only reclassify if the task kind was set by a specific sub-command.
        if task.kind == TaskKind.GENERAL and task.prompt:
            # Query the LLM for classification, but DON'T change the kind.
            # The classification is used only for the rationale.
            route = await self.model_router.plan_task(task.prompt)
            if "raw" in route:
                try:
                    parsed = json.loads(route["raw"])
                    rationale = parsed.get("rationale", "Planned with model router.")
                except Exception:
                    rationale = "Using agentic loop for general task."
            else:
                rationale = route.get("rationale", "Using agentic loop for general task.")
            # Do NOT override task.kind -- keep GENERAL so agentic loop handles it
        elif task.prompt:
            # For specialized sub-commands, try to reclassify.
            route = await self.model_router.plan_task(task.prompt)
            if "raw" in route:
                try:
                    parsed = json.loads(route["raw"])
                    if parsed.get("kind"):
                        task.kind = TaskKind(parsed["kind"])
                    rationale = parsed.get("rationale", "Planned with model router.")
                except Exception:
                    rationale = "Planned with heuristic fallback."
            else:
                task.kind = TaskKind(route["kind"])
                rationale = route["rationale"]

        steps = self._steps_for_kind(task.kind)
        return ExecutionPlan(task=task, rationale=rationale, steps=steps)

    def _steps_for_kind(self, kind: TaskKind) -> list[ExecutionStep]:
        """
        Get the pre-defined step template for a task kind.

        Each task kind has a specific sequence of steps that represents
        the expected workflow. These templates are based on domain
        knowledge about how each type of task should be executed.

        RISK LEVELS:
            Steps are assigned risk levels that control approval behavior:
            - LOW: No approval needed (reading, listing).
            - MEDIUM: Approval may be needed (downloading, navigating).
            - HIGH: Approval always needed (submitting forms, running code).
            - CRITICAL: Explicit confirmation needed (sending emails).

        Args:
            kind: The task kind to get steps for.

        Returns:
            A list of ExecutionStep objects, or the GENERAL template
            if the kind is unknown.
        """
        plans: dict[TaskKind, list[ExecutionStep]] = {
            TaskKind.FORM_AUTOMATION: [
                ExecutionStep(name="open_form", description="Open the target form and inspect fields."),
                ExecutionStep(name="generate_data", description="Generate or load submission values."),
                ExecutionStep(name="fill_form", description="Fill form fields and handle validation."),
                ExecutionStep(name="submit_form", description="Submit the form responses.", requires_approval=True, risk_level=RiskLevel.HIGH),
                ExecutionStep(name="export_results", description="Persist submission logs and exports."),
            ],
            TaskKind.VIDEO_DOWNLOAD: [
                ExecutionStep(name="open_site", description="Open the target page and inspect DOM/network."),
                ExecutionStep(name="discover_media", description="Extract direct media URLs."),
                ExecutionStep(name="download_media", description="Download media files with retries.", requires_approval=True, risk_level=RiskLevel.MEDIUM),
                ExecutionStep(name="write_manifest", description="Persist download manifest and logs."),
            ],
            TaskKind.SCRAPING: [
                ExecutionStep(name="discover_sources", description="Collect source URLs from prompt or seeds."),
                ExecutionStep(name="capture_pages", description="Fetch and parse pages."),
                ExecutionStep(name="normalize_data", description="Convert captures to structured records."),
                ExecutionStep(name="export_dataset", description="Write dataset and summary outputs."),
            ],
            TaskKind.API_REQUEST: [
                ExecutionStep(name="prepare_request", description="Build the API request from task parameters."),
                ExecutionStep(name="execute_request", description="Send the HTTP request.", requires_approval=True, risk_level=RiskLevel.MEDIUM),
                ExecutionStep(name="parse_response", description="Parse and validate the response."),
                ExecutionStep(name="export_result", description="Save response data."),
            ],
            TaskKind.CODE_EXECUTION: [
                ExecutionStep(name="generate_code", description="Generate code from the task description."),
                ExecutionStep(name="review_code", description="Present code for user review.", requires_approval=True, risk_level=RiskLevel.HIGH),
                ExecutionStep(name="execute_code", description="Run the code in a sandbox."),
                ExecutionStep(name="capture_output", description="Capture and save output."),
            ],
            TaskKind.EMAIL: [
                ExecutionStep(name="compose_email", description="Draft the email content."),
                ExecutionStep(name="review_draft", description="Present draft for review.", requires_approval=True, risk_level=RiskLevel.HIGH),
                ExecutionStep(name="send_email", description="Send via SMTP.", requires_approval=True, risk_level=RiskLevel.CRITICAL),
            ],
            TaskKind.DATA_TRANSFORM: [
                ExecutionStep(name="load_data", description="Load the source data file."),
                ExecutionStep(name="transform", description="Apply filters, aggregations, or transformations."),
                ExecutionStep(name="export_result", description="Save the transformed data."),
            ],
            TaskKind.FILE_MANAGEMENT: [
                ExecutionStep(name="discover_files", description="List and analyze files."),
                ExecutionStep(name="execute_operation", description="Perform file operations.", requires_approval=True, risk_level=RiskLevel.HIGH),
                ExecutionStep(name="report", description="Report results."),
            ],
            TaskKind.WORKFLOW: [
                ExecutionStep(name="load_workflow", description="Load and validate workflow definition."),
                ExecutionStep(name="execute_steps", description="Run workflow steps sequentially."),
                ExecutionStep(name="report", description="Generate execution report."),
            ],
            TaskKind.JOB_APPLICATION: [
                ExecutionStep(name="navigate_to_job", description="Navigate to the job posting page and understand the role."),
                ExecutionStep(name="analyze_requirements", description="Extract job requirements, qualifications, and application process."),
                ExecutionStep(name="find_application", description="Locate the application form or 'Apply' button."),
                ExecutionStep(name="fill_application", description="Fill in application fields (name, email, experience, etc.).", requires_approval=True, risk_level=RiskLevel.HIGH),
                ExecutionStep(name="upload_resume", description="Upload resume and any required documents.", requires_approval=True, risk_level=RiskLevel.HIGH),
                ExecutionStep(name="review_submission", description="Review all filled fields before submission."),
                ExecutionStep(name="submit_application", description="Submit the job application.", requires_approval=True, risk_level=RiskLevel.CRITICAL),
            ],
            TaskKind.RESEARCH: [
                ExecutionStep(name="search_and_discover", description="Search the web for relevant information and sources."),
                ExecutionStep(name="read_and_extract", description="Read top sources and extract key information."),
                ExecutionStep(name="analyze_and_synthesize", description="Analyze findings and identify patterns or answers."),
                ExecutionStep(name="compile_report", description="Compile a comprehensive summary report."),
            ],
            TaskKind.GENERAL: [
                ExecutionStep(name="analyze_task", description="Use the agentic loop to understand and plan the task."),
                ExecutionStep(name="execute_tools", description="Iteratively call tools to complete the objective."),
                ExecutionStep(name="compile_result", description="Compile final answer and artifacts."),
            ],
        }
        # Fallback to GENERAL template for unknown kinds.
        return plans.get(kind, plans[TaskKind.GENERAL])


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. The planner is the "strategist" — it decides WHAT to do, not HOW.
#   2. Two-phase approach: LLM classification + pre-defined templates.
#   3. GENERAL tasks stay GENERAL (agentic loop handles them).
#   4. Step templates encode domain knowledge about task workflows.
#   5. Risk levels on steps control approval behavior.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   orchestrator.py → planner.build_plan(task) → ExecutionPlan
#   The plan is logged and passed to hooks, but the actual execution
#   is handled by the dispatched service (not the plan directly).
#
# IMPROVEMENT SUGGESTIONS:
#   - Make step templates configurable (YAML files).
#   - Add dynamic step generation (LLM creates custom steps).
#   - Consider plan validation (ensure steps are executable).
#   - Add plan optimization (merge redundant steps).
# =============================================================================
