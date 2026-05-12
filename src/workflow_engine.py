"""
=============================================================================
workflow_engine.py â€” YAML Workflow Pipeline Executor
=============================================================================

ROLE IN THE SYSTEM:
    This module executes YAML-defined multi-step workflows. A workflow
    is a sequence of steps, each referencing a tool from the registry.
    It supports:

    1. YAML Loading: Load workflow definitions from .yaml files.
    2. Step Execution: Run each step using the tool registry.
    3. Conditional Execution: Skip steps based on conditions.
    4. Error Handling: fail/skip/retry strategies per step.
    5. Argument Templating: Reference previous step outputs.
    6. Approval Gates: Optional approval before each step.

INTERACTIONS WITH OTHER MODULES:
    - orchestrator.py: Dispatches WORKFLOW tasks here.
    - tools/__init__.py: Uses ToolRegistry to look up and execute tools.
    - approval.py: Gates steps behind user approval.

LEARNING NOTES:
    - YAML is a human-readable data format (superset of JSON).
    - Argument templating uses {{step_name.field}} syntax.
    - Step outputs are accumulated in step_outputs for cross-step references.
=============================================================================
"""



from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .approval import ApprovalGate, ApprovalRejectedError
from .error_handling import with_timeout
from .models import EventLevel, RunContext, StepStatus, TaskRequest
from .run_logger import RunLogger
from .tools import ToolRegistry, auto_discover
from .utils import write_json


class WorkflowStep:
    """
    Single step in a workflow pipeline.

    FIELDS:
        name: Human-readable step name.
        tool: Tool to execute (must be registered in the tool registry).
        arguments: Arguments to pass to the tool.
        condition: Optional condition expression (e.g., "step_name.success == true").
        on_error: Error handling strategy ("fail", "skip", "retry").
        retry_count: Number of retry attempts (for on_error="retry").
        timeout: Maximum execution time in seconds.
        requires_approval: Whether to request user approval before execution.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.name: str = config.get("name", "unnamed")
        self.tool: str = config["tool"]
        self.arguments: dict[str, Any] = config.get("arguments", {})
        self.condition: str | None = config.get("condition")
        self.on_error: str = config.get("on_error", "fail")  # "fail", "skip", "retry"
        self.retry_count: int = config.get("retry_count", 1)
        self.timeout: float = config.get("timeout", 60.0)
        self.requires_approval: bool = config.get("requires_approval", False)
        self.status: StepStatus = StepStatus.PENDING
        self.result: Any = None
        self.error: str | None = None


class WorkflowEngine:
    """
    Execute YAML-defined workflows using the tool registry.

    USAGE:
        engine = WorkflowEngine(tool_registry, logger, approval_gate)
        steps = engine.load_workflow(Path("workflow.yaml"))
        result = await engine.execute(steps, context, task, tool_context=ctx)
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        logger: RunLogger,
        approval_gate: ApprovalGate,
    ) -> None:
        self.tool_registry = tool_registry
        self.logger = logger
        self.approval_gate = approval_gate

    def load_workflow(self, path: Path) -> list[WorkflowStep]:
        """
        Load workflow definition from a YAML file.

        Args:
            path: Path to the YAML file.

        Returns:
            List of WorkflowStep objects.
        """
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        steps_data = data.get("steps", [])
        return [WorkflowStep(s) for s in steps_data]

    def parse_workflow(self, definition: dict[str, Any]) -> list[WorkflowStep]:
        """
        Parse workflow from a dict (inline definition).

        Args:
            definition: Dict with "steps" key.

        Returns:
            List of WorkflowStep objects.
        """
        return [WorkflowStep(s) for s in definition.get("steps", [])]

    async def execute(
        self,
        steps: list[WorkflowStep],
        run_context: RunContext,
        task: TaskRequest,
        tool_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Run all workflow steps sequentially.

        STEP EXECUTION:
            1. Check condition (skip if not met).
            2. Look up tool in registry.
            3. Request approval if needed.
            4. Resolve argument templates.
            5. Execute with timeout and retry.
            6. Record result in step_outputs.

        Args:
            steps: The workflow steps to execute.
            run_context: The run context.
            task: The task request.
            tool_context: Dict of subsystems tools can access.

        Returns:
            Dict with total_steps, executed, succeeded, failed, skipped, results_path.
        """
        auto_discover()
        ctx = tool_context or {}
        ctx.setdefault("run_context", run_context)
        results: list[dict[str, Any]] = []
        # Accumulates outputs from completed steps for cross-step references.
        step_outputs: dict[str, Any] = {}

        for idx, step in enumerate(steps, 1):
            self.logger.event("workflow.step_start", f"Step {idx}/{len(steps)}: {step.name}", tool=step.tool)

            # Check condition (skip if not met).
            if step.condition:
                if not self._evaluate_condition(step.condition, step_outputs):
                    step.status = StepStatus.SKIPPED
                    self.logger.event("workflow.step_skipped", f"Condition not met: {step.condition}")
                    results.append({"step": step.name, "status": "skipped", "reason": "condition_not_met"})
                    continue

            # Look up tool in registry.
            tool_fn = self.tool_registry.get(step.tool)
            if not tool_fn:
                step.status = StepStatus.FAILED
                step.error = f"Unknown tool: {step.tool}"
                results.append({"step": step.name, "status": "failed", "error": step.error})
                if step.on_error == "fail":
                    break
                continue

            # Request approval if needed.
            if step.requires_approval and task.require_approval:
                try:
                    self.approval_gate.request(
                        run_context,
                        step=f"workflow:{step.name}",
                        action_summary=f"Execute step '{step.name}' using tool '{step.tool}'",
                        target=json.dumps(step.arguments, default=str)[:300],
                        evidence={"tool": step.tool, "arguments": step.arguments},
                    )
                except ApprovalRejectedError:
                    step.status = StepStatus.FAILED
                    step.error = "User rejected"
                    results.append({"step": step.name, "status": "rejected"})
                    break

            # Resolve argument templates and execute.
            resolved_args = self._resolve_arguments(step.arguments, step_outputs)
            step.status = StepStatus.RUNNING
            success = False
            for attempt in range(step.retry_count):
                try:
                    result = await with_timeout(
                        tool_fn(**resolved_args, _context=ctx),
                        timeout=step.timeout,
                        label=f"workflow:{step.name}",
                    )
                    step.result = result
                    step.status = StepStatus.COMPLETED
                    step_outputs[step.name] = result
                    results.append({"step": step.name, "status": "completed", "result": result})
                    success = True
                    self.logger.event("workflow.step_complete", f"Step {step.name} completed.")
                    break
                except Exception as exc:
                    step.error = str(exc)
                    self.logger.event("workflow.step_error", f"Step {step.name} attempt {attempt + 1} failed: {exc}", level=EventLevel.WARNING)

            if not success:
                step.status = StepStatus.FAILED
                results.append({"step": step.name, "status": "failed", "error": step.error})
                if step.on_error == "fail":
                    break

        # Export results.
        export_path = Path(run_context.exports_dir) / "workflow_results.json"
        write_json(export_path, {"steps": results})

        succeeded = sum(1 for r in results if r["status"] == "completed")
        return {
            "total_steps": len(steps),
            "executed": len(results),
            "succeeded": succeeded,
            "failed": sum(1 for r in results if r["status"] == "failed"),
            "skipped": sum(1 for r in results if r["status"] == "skipped"),
            "results_path": str(export_path),
        }

    def _evaluate_condition(self, condition: str, step_outputs: dict[str, Any]) -> bool:
        """
        Evaluate a simple condition expression.

        FORMAT: "step_name.field == value" or "step_name.field"

        Args:
            condition: The condition expression.
            step_outputs: Accumulated step outputs.

        Returns:
            True if the condition is met.
        """
        try:
            parts = condition.split(".")
            if len(parts) >= 2:
                step_name = parts[0]
                field = parts[1]
                output = step_outputs.get(step_name, {})
                if isinstance(output, dict):
                    val = output.get(field)
                    if "==" in condition:
                        expected = condition.split("==")[-1].strip().lower()
                        return str(val).lower() == expected
                    return bool(val)
            return True
        except Exception:
            return True

    def _resolve_arguments(self, arguments: dict[str, Any], step_outputs: dict[str, Any]) -> dict[str, Any]:
        """
        Replace {{step_name.field}} references with actual values.

        EXAMPLE:
            arguments: {"url": "{{discover.url}}"}
            step_outputs: {"discover": {"url": "https://example.com"}}
            result: {"url": "https://example.com"}

        Args:
            arguments: The argument dict with template references.
            step_outputs: Accumulated step outputs.

        Returns:
            Resolved argument dict.
        """
        resolved: dict[str, Any] = {}
        for key, value in arguments.items():
            if isinstance(value, str) and "{{" in value:
                import re
                def replacer(match: re.Match) -> str:
                    ref = match.group(1).strip()
                    parts = ref.split(".")
                    if len(parts) >= 2:
                        output = step_outputs.get(parts[0], {})
                        if isinstance(output, dict):
                            return str(output.get(parts[1], match.group(0)))
                    return match.group(0)
                resolved[key] = re.sub(r"\{\{(.+?)\}\}", replacer, value)
            else:
                resolved[key] = value
        return resolved


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. YAML workflows provide a declarative way to define multi-step tasks.
#   2. Argument templating enables data flow between steps.
#   3. Conditional execution allows branching logic.
#   4. Error handling strategies (fail/skip/retry) provide flexibility.
#   5. Approval gates can be placed before any step.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   orchestrator._run_workflow() â†’ WorkflowEngine.execute()
#   The engine uses ToolRegistry for tool lookup and ApprovalGate for safety.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add parallel step execution (independent steps).
#   - Add step-level logging verbosity control.
#   - Support workflow composition (call sub-workflows).
#   - Add workflow validation before execution.
# =============================================================================

