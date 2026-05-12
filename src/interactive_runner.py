"""
=============================================================================
interactive_runner.py — Rich-Based Interactive Execution Display
=============================================================================

ROLE IN THE SYSTEM:
    This module provides a beautiful, real-time execution display that shows
    the agent's thinking, tool calls, and progress as they happen. It wraps
    the orchestrator's execute() call with Rich live panels.

    The InteractiveRunner:
    1. Shows a live progress panel with the agent's current state
    2. Displays the agent's plan as a checklist with ✓/✗ markers
    3. Shows tool calls and results as they happen
    4. Handles clarification questions inline with Rich prompts
    5. Supports Ctrl+C graceful interruption

INTERACTIONS WITH OTHER MODULES:
    - cli.py: Creates and uses InteractiveRunner for task execution.
    - orchestrator.py: Wraps orchestrator.execute() calls.
    - models.py: Uses AgentStep for progress tracking.
=============================================================================
"""

from __future__ import annotations

import time
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text
from rich.layout import Layout
from rich.columns import Columns
from rich import box

from .models import AgentStep


class InteractiveRunner:
    """
    Rich-based interactive execution display.

    Provides real-time feedback to the user during agent execution,
    showing thoughts, tool calls, plan progress, and results.
    """

    def __init__(self, console: Console | None = None):
        self.console = console or Console()
        self.steps: list[AgentStep] = []
        self.current_thought: str = ""
        self.current_tool: str = ""
        self.plan: list[str] = []
        self.task_description: str = ""
        self.start_time: float = 0.0
        self.max_steps: int = 50

    def _build_display(self) -> Panel:
        """Build the Rich panel showing current agent state."""
        parts: list[str] = []

        # Header
        elapsed = time.monotonic() - self.start_time if self.start_time else 0
        step_count = len(self.steps)
        header = f"🤖 [bold cyan]Agent Working[/] | Step {step_count}/{self.max_steps} | ⏱ {elapsed:.0f}s"
        parts.append(header)
        parts.append("")

        # Plan display
        if self.plan:
            parts.append("[bold]📋 Plan:[/]")
            completed_steps = len(self.steps)
            for i, step_desc in enumerate(self.plan):
                if i < completed_steps:
                    parts.append(f"  [green]✓[/] [dim]{step_desc}[/]")
                elif i == completed_steps:
                    parts.append(f"  [yellow]→[/] [bold]{step_desc}[/] [yellow](in progress)[/]")
                else:
                    parts.append(f"  [dim]○ {step_desc}[/]")
            parts.append("")

        # Current thought
        if self.current_thought:
            thought_preview = self.current_thought[:200]
            if len(self.current_thought) > 200:
                thought_preview += "..."
            parts.append(f"[bold]💭 Thinking:[/] [italic]{thought_preview}[/]")
            parts.append("")

        # Current tool call
        if self.current_tool:
            parts.append(f"[bold]🔧 Using:[/] [cyan]{self.current_tool}[/]")
            parts.append("")

        # Recent results (last 3)
        recent = self.steps[-3:] if self.steps else []
        if recent:
            parts.append("[bold]📝 Recent Activity:[/]")
            for step in recent:
                tool_name = step.tool_call.tool_name if step.tool_call else "think"
                if step.tool_result:
                    status = "[green]✓[/]" if step.tool_result.success else "[red]✗[/]"
                    error = f" — {step.tool_result.error[:80]}" if step.tool_result.error else ""
                    parts.append(f"  {status} Step {step.step_number}: {tool_name}{error}")
                else:
                    parts.append(f"  [dim]— Step {step.step_number}: {tool_name}[/]")

        display_text = "\n".join(parts)
        return Panel(
            display_text,
            title=f"[bold blue]🎯 {self.task_description[:60]}[/]",
            border_style="blue",
            padding=(1, 2),
        )

    def on_step(self, step: AgentStep) -> None:
        """Callback invoked after each agent step."""
        self.steps.append(step)
        self.current_thought = step.thought
        if step.tool_call:
            self.current_tool = step.tool_call.tool_name

    def display_result(self, result: dict[str, Any]) -> None:
        """Display the final result to the user."""
        status = result.get("status", "unknown")
        final_answer = result.get("result", {}).get("final_answer") if isinstance(result.get("result"), dict) else None

        if status == "succeeded" and final_answer:
            self.console.print()
            self.console.print(Panel(
                final_answer,
                title="[bold green]✅ Task Completed[/]",
                border_style="green",
                padding=(1, 2),
            ))
        elif status == "rejected":
            self.console.print()
            self.console.print(Panel(
                result.get("error", "Task was rejected."),
                title="[bold yellow]⚠️ Task Rejected[/]",
                border_style="yellow",
                padding=(1, 2),
            ))
        else:
            self.console.print()
            self.console.print(Panel(
                result.get("error", str(result)),
                title="[bold red]❌ Task Failed[/]",
                border_style="red",
                padding=(1, 2),
            ))

        # Show metrics summary
        metrics = result.get("metrics")
        if metrics:
            elapsed = metrics.get("duration_sec", 0)
            steps = result.get("result", {}).get("steps_taken", 0) if isinstance(result.get("result"), dict) else 0
            self.console.print(
                f"\n[dim]📊 {steps} steps | {elapsed:.1f}s elapsed[/]"
            )

    def display_clarification(self, questions: list[str], context: str = "") -> list[str]:
        """Display clarification questions and collect answers."""
        self.console.print()
        self.console.print(Panel(
            "The agent needs more information before proceeding.",
            title="[bold yellow]🤔 Clarification Needed[/]",
            border_style="yellow",
        ))

        if context:
            self.console.print(f"  [dim]{context}[/]")

        answers: list[str] = []
        for q in questions:
            self.console.print(f"\n  [bold]❓ {q}[/]")
            answer = Prompt.ask("  [cyan]→[/]")
            answers.append(answer)

        return answers
