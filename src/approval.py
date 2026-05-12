"""
=============================================================================
approval.py — Human-in-the-Loop Approval Gate
=============================================================================

ROLE IN THE SYSTEM:
    This module implements the approval gate — the mechanism that pauses
    execution to ask the user for permission before performing risky
    actions. It's the "human-in-the-loop" safety mechanism.

    APPROVAL FLOW:
        1. A tool or service wants to perform a risky action.
        2. ApprovalGate.request() is called with the action details.
        3. A Rich panel is displayed showing the risk level and evidence.
        4. The user types 'y' to approve or 'n' to reject.
        5. If the user doesn't respond within timeout_seconds, it auto-rejects.
        6. The decision is recorded in the database and audit log.

    RISK-BASED APPROVAL:
        - LOW: Auto-approved if auto_approve_low_risk is enabled.
        - MEDIUM/HIGH: Always requires user input.
        - CRITICAL: Extra warnings and confirmation.

INTERACTIONS WITH OTHER MODULES:
    - orchestrator.py: Receives the ApprovalGate from runtime.
    - agentic_loop.py: Calls request() before executing risky tools.
    - workflow_engine.py: Calls request() for workflow step approval.
    - form_tools.py: Calls request() before form submission.
    - storage.py: Persists approval checkpoints via upsert_approval().
    - sandbox.py: AuditLog records all approval decisions.

LEARNING NOTES:
    - Threading is used for timeout on input() — Python's input() blocks
      the thread, so we run it in a daemon thread with a join timeout.
    - Rich panels provide color-coded risk visualization.
    - Every decision is persisted for audit compliance.
=============================================================================
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel

from .models import ApprovalCheckpoint, ApprovalStatus, RiskLevel, RunContext, RunStatus
from .sandbox import AuditLog
from .storage import RunRepository
from .utils import write_json


class ApprovalRejectedError(RuntimeError):
    """Raised when the user rejects an approval request."""
    pass


class ApprovalTimeoutError(RuntimeError):
    """Raised when the approval request times out."""
    pass


# Color mapping for risk levels in the Rich panel.
RISK_COLORS = {
    RiskLevel.LOW: "green",
    RiskLevel.MEDIUM: "yellow",
    RiskLevel.HIGH: "red",
    RiskLevel.CRITICAL: "bold red",
}


class ApprovalGate:
    """
    Prompts the user for approval of risky actions.

    USAGE:
        gate = ApprovalGate(repository, audit_log, auto_approve_low_risk=True)
        try:
            gate.request(
                context,
                step="tool:browse_navigate",
                action_summary="Navigate to https://example.com",
                target="https://example.com",
                evidence={"url": "https://example.com"},
                risk_level=RiskLevel.MEDIUM,
            )
            # User approved — continue.
        except ApprovalRejectedError:
            # User rejected — try alternative.
        except ApprovalTimeoutError:
            # No response — abort.

    THREADING MODEL:
        input() blocks the thread. To implement a timeout, we run it in
        a daemon thread and join with a timeout. If the join times out,
        the thread is abandoned (it's a daemon, so it won't prevent exit).
    """

    def __init__(
        self,
        repository: RunRepository,
        audit_log: AuditLog | None = None,
        *,
        auto_approve_low_risk: bool = False,
        timeout_seconds: float = 300.0,
    ):
        """
        Args:
            repository: For persisting approval decisions.
            audit_log: For recording security audit events.
            auto_approve_low_risk: If True, LOW-risk actions skip the prompt.
            timeout_seconds: How long to wait for user input before auto-rejecting.
        """
        self.repository = repository
        self.audit_log = audit_log
        self.auto_approve_low_risk = auto_approve_low_risk
        self.timeout_seconds = timeout_seconds
        self.console = Console()

    def request(
        self,
        context: RunContext,
        step: str,
        action_summary: str,
        target: str | None,
        evidence: dict,
        risk_level: RiskLevel = RiskLevel.MEDIUM,
    ) -> None:
        """
        Request user approval for a risky action.

        This method BLOCKS until the user approves, rejects, or timeout.

        Args:
            context: The current run context.
            step: Description of the step requiring approval.
            action_summary: What the agent wants to do (human-readable).
            target: URL or resource being acted upon.
            evidence: Supporting data (tool args, reasoning, etc.).
            risk_level: How dangerous this action is.

        Raises:
            ApprovalRejectedError: If the user rejects.
            ApprovalTimeoutError: If the user doesn't respond in time.
        """
        # Create the approval checkpoint record.
        checkpoint = ApprovalCheckpoint(
            run_id=context.run_id,
            step=step,
            action_summary=action_summary,
            target=target,
            risk_level=risk_level,
            evidence=evidence,
        )
        # Persist to database and update run status.
        self.repository.upsert_approval(checkpoint)
        context.status = RunStatus.WAITING_APPROVAL
        self.repository.update_run_status(context, RunStatus.WAITING_APPROVAL)
        write_json(Path(context.run_dir) / "approval.json", checkpoint.model_dump(mode="json"))

        # Auto-approve low-risk actions if configured.
        if self.auto_approve_low_risk and risk_level == RiskLevel.LOW:
            checkpoint.resolved_at = datetime.now(UTC)
            checkpoint.status = ApprovalStatus.AUTO_APPROVED
            checkpoint.resolution_note = "Auto-approved (low risk)."
            self._persist_decision(context, checkpoint)
            self._audit("auto_approved", context.run_id, step, action_summary, risk_level)
            return

        # Display the approval panel with color-coded risk level.
        risk_color = RISK_COLORS.get(risk_level, "white")
        panel_content = (
            f"[bold]{action_summary}[/bold]\n\n"
            f"Risk: [{risk_color}]{risk_level.value.upper()}[/{risk_color}]\n"
            f"Target: {target or 'n/a'}\n\n"
        )
        if evidence:
            for key, val in evidence.items():
                panel_content += f"  {key}: {str(val)[:200]}\n"

        self.console.print(
            Panel.fit(
                panel_content,
                title=f"[!] Approval needed -- {context.run_id}",
                border_style=risk_color,
            )
        )

        # Prompt for user input with timeout.
        response = self._prompt_with_timeout(
            f"Approve this action? [y/N] (timeout in {int(self.timeout_seconds)}s): "
        )
        checkpoint.resolved_at = datetime.now(UTC)

        # Handle the response.
        if response in {"y", "yes"}:
            checkpoint.status = ApprovalStatus.APPROVED
            checkpoint.resolution_note = "Approved inline from CLI."
            self._persist_decision(context, checkpoint, status=RunStatus.APPROVED)
            self._audit("approved", context.run_id, step, action_summary, risk_level)
            return

        if response == "__timeout__":
            checkpoint.status = ApprovalStatus.TIMED_OUT
            checkpoint.resolution_note = f"Timed out after {self.timeout_seconds}s."
            self._persist_decision(context, checkpoint, status=RunStatus.REJECTED)
            self._audit("timed_out", context.run_id, step, action_summary, risk_level)
            raise ApprovalTimeoutError(f"Approval timed out for {context.run_id}")

        # Default: rejection.
        checkpoint.status = ApprovalStatus.REJECTED
        checkpoint.resolution_note = "Rejected inline from CLI."
        self._persist_decision(context, checkpoint, status=RunStatus.REJECTED)
        self._audit("rejected", context.run_id, step, action_summary, risk_level)
        raise ApprovalRejectedError(f"User rejected approval for {context.run_id}")

    def _persist_decision(
        self,
        context: RunContext,
        checkpoint: ApprovalCheckpoint,
        status: RunStatus | None = None,
    ) -> None:
        """
        Persist the approval decision to database and file.

        Args:
            context: The run context (status updated in-place).
            checkpoint: The approval checkpoint with the decision.
            status: New run status (if not None).
        """
        self.repository.upsert_approval(checkpoint)
        if status:
            context.status = status
            self.repository.update_run_status(context, status)
        write_json(Path(context.run_dir) / "approval.json", checkpoint.model_dump(mode="json"))

    def _audit(self, decision: str, run_id: str, step: str, action: str, risk_level: RiskLevel) -> None:
        """
        Record the approval decision in the audit log.

        Args:
            decision: The decision string ("approved", "rejected", etc.).
            run_id: The run identifier.
            step: The step description.
            action: The action description.
            risk_level: The risk level.
        """
        if self.audit_log:
            self.audit_log.record_approval(
                run_id=run_id, step=step, action=action,
                granted=decision in ("approved", "auto_approved"),
                risk_level=risk_level.value,
            )

    def _prompt_with_timeout(self, prompt_text: str) -> str:
        """
        Prompt for input with a timeout. Returns '__timeout__' on expiry.

        THREADING APPROACH:
            Python's input() blocks the thread. To implement a timeout:
            1. Run input() in a daemon thread.
            2. Join the thread with a timeout.
            3. If the join times out, return "__timeout__".

            Daemon threads are automatically killed when the main thread
            exits, so abandoned input threads don't prevent shutdown.

        Args:
            prompt_text: The prompt to display.

        Returns:
            The user's input (lowercased, stripped), or "__timeout__".
        """
        result: list[str] = []

        def read_input() -> None:
            try:
                result.append(input(prompt_text).strip().lower())
            except EOFError:
                result.append("n")

        thread = threading.Thread(target=read_input, daemon=True)
        thread.start()
        thread.join(timeout=self.timeout_seconds)

        if not result:
            self.console.print("\n[yellow]Approval timed out.[/yellow]")
            return "__timeout__"
        return result[0]


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. The approval gate is the "human-in-the-loop" safety mechanism.
#   2. Risk levels control approval behavior (auto-approve LOW, prompt for HIGH).
#   3. Rich panels provide color-coded risk visualization.
#   4. Threading enables timeout on blocking input() calls.
#   5. Every decision is persisted in database + audit log.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   agentic_loop.py → approval_gate.request() → user sees panel →
#   user approves/rejects → decision recorded → loop continues/aborts.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add Web UI approval (not just CLI).
#   - Add approval rules (e.g., "always approve domain X").
#   - Add approval history viewer.
#   - Consider async input() for better concurrency.
#   - Add confirmation for CRITICAL risk (type "confirm" to proceed).
# =============================================================================
