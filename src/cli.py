"""
=============================================================================
cli.py — Typer CLI Application with ~30 Commands
=============================================================================

ROLE IN THE SYSTEM:
    This module defines the entire command-line interface using Typer.
    It exposes ~30 commands organized into sub-command groups:

    CORE:
        - run: Execute any task using natural language.
        - approve/reject: Resolve pending approval requests.
        - tools: List all available tools.
        - hooks_list: List registered hooks.
        - audit: Show security audit log.

    SUB-COMMANDS (via Typer sub-apps):
        - form submit: Form automation.
        - video fetch: Video download.
        - scrape run: Web scraping.
        - profile init/index: User profile management.
        - daemon start/stop/status: Background daemon control.
        - runs list/show/replay/timeline: Run inspection.
        - workflow run: Execute YAML workflows.
        - plugin list/discover: Plugin management.
        - metrics dashboard/run: Metrics and observability.

INTERACTIONS WITH OTHER MODULES:
    - runtime.py: AgentRuntime wires all subsystems.
    - orchestrator.py: AgentOrchestrator dispatches tasks.
    - config.py: AgentSettings for configuration.
    - All service modules: Indirectly via orchestrator.

LEARNING NOTES:
    - Typer: A modern CLI framework built on top of Click. Uses Python
      type hints for argument parsing and help generation.
    - Sub-apps: Typer allows grouping commands into sub-apps (e.g.,
      'agent form submit', 'agent video fetch').
    - asyncio.run(): Bridges sync CLI code with async service code.
    - Rich Console/Table: Formatted, color-coded terminal output.
=============================================================================
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from .config import AgentSettings, ensure_agent_home
from .daemon_service import parse_task_request
from .models import AgentStep, FormInputMode, OutputFormat, TaskKind, TaskRequest
from .orchestrator import AgentOrchestrator
from .runtime import AgentRuntime
from .utils import slugify, write_json

# Main CLI app and sub-apps for command grouping.
# Sub-apps create command groups like 'agent form submit', 'agent video fetch'.
app = typer.Typer(help="Local autonomous agent -- v0.3.0")
form_app = typer.Typer(help="Form automation commands.")
video_app = typer.Typer(help="Video downloader commands.")
scrape_app = typer.Typer(help="Scraping commands.")
profile_app = typer.Typer(help="Profile and document memory commands.")
daemon_app = typer.Typer(help="Background daemon commands.")
runs_app = typer.Typer(help="Run inspection commands.")
workflow_app = typer.Typer(help="Workflow commands.")
plugin_app = typer.Typer(help="Plugin management commands.")
metrics_app = typer.Typer(help="Metrics and observability commands.")

# Register sub-apps with the main app.
# This creates command groups: 'agent form ...', 'agent video ...', etc.
app.add_typer(form_app, name="form")
app.add_typer(video_app, name="video")
app.add_typer(scrape_app, name="scrape")
app.add_typer(profile_app, name="profile")
app.add_typer(daemon_app, name="daemon")
app.add_typer(runs_app, name="runs")
app.add_typer(workflow_app, name="workflow")
app.add_typer(plugin_app, name="plugin")
app.add_typer(metrics_app, name="metrics")

# Rich console for formatted terminal output.
console = Console()


def _runtime() -> AgentRuntime:
    """
    Create a fully-wired AgentRuntime instance.

    LEARNING NOTE:
        This is called by each command that needs the runtime.
        AgentSettings() reads from .env file and environment variables.
        ensure_agent_home() creates the agent's home directory structure.
    """
    settings = AgentSettings()
    ensure_agent_home(settings)
    return AgentRuntime(settings)


def daemon_status(settings: AgentSettings) -> dict:
    """
    Read the daemon's status.json file.

    Returns:
        Dict with pid, state, and heartbeat timestamp.
        Returns {"state": "not_running"} if no status file exists.
    """
    status_path = settings.daemon_dir / "status.json"
    if not status_path.exists():
        return {"state": "not_running"}
    return json.loads(status_path.read_text(encoding="utf-8"))


def maybe_enqueue(settings: AgentSettings, task: TaskRequest, background: bool) -> Optional[dict]:
    """
    If background=True, write the task to the queue directory for daemon pickup.

    LEARNING NOTE:
        model_dump(mode="json") converts the Pydantic model to a JSON-serializable
        dict. This is necessary because write_json() uses json.dumps() internally,
        which can't serialize Pydantic models directly.
    """
    if not background:
        return None
    ensure_agent_home(settings)
    payload = task.model_dump(mode="json")
    # Generate a descriptive filename: "scraping-my-search-query.json"
    queue_file = settings.queue_dir / f"{task.kind.value}-{slugify(task.prompt or task.url or 'task')}.json"
    write_json(queue_file, payload)
    return {"queued": True, "queue_file": str(queue_file)}


def extract_first_url(text: str) -> str | None:
    """
    Extract the first URL from a text string using regex.

    LEARNING NOTE:
        `https?://\\S+` matches http:// or https:// followed by
        non-whitespace characters. The rstrip(".,)") removes trailing
        punctuation that might be part of the sentence, not the URL.
    """
    match = re.search(r"https?://\S+", text)
    return match.group(0).rstrip(".,)") if match else None


async def execute_task(task: TaskRequest) -> dict:
    """
    Execute a task by creating a runtime and orchestrator.
    Basic execution without interactive features.
    """
    rt = _runtime()
    orchestrator = AgentOrchestrator(rt)
    return await orchestrator.execute(task)


async def execute_task_interactive(task: TaskRequest) -> dict:
    """
    Execute a task with interactive clarification and live progress.

    This function wires up:
    1. A clarification callback that asks the user questions via Rich prompts
    2. A progress callback that displays each agent step in real-time
    """
    rt = _runtime()
    orchestrator = AgentOrchestrator(rt)
    step_count = 0

    async def ask_user(question: str) -> str:
        """Display an agent question and get user input."""
        console.print()
        console.print(Panel(
            Text(question, style="bold white"),
            title="[bold yellow]🤔 Agent needs clarification[/]",
            border_style="yellow",
            padding=(1, 2),
        ))
        answer = Prompt.ask("[bold cyan]Your answer[/]")
        console.print()
        return answer

    def on_progress(step: AgentStep) -> None:
        """Display each agent step in real-time with Rich formatting."""
        nonlocal step_count
        step_count += 1

        # Display thought
        if step.thought:
            thought_text = step.thought[:300]
            console.print(Panel(
                Text(thought_text, style="italic"),
                title=f"[bold blue]🧠 Step {step.step_number} — Thought[/]",
                border_style="blue",
                padding=(0, 1),
            ))

        # Display tool call
        if step.tool_call:
            tool_info = f"[bold cyan]{step.tool_call.tool_name}[/]"
            if step.tool_call.arguments:
                import json
                args_str = json.dumps(step.tool_call.arguments, default=str)[:200]
                tool_info += f"\n[dim]{args_str}[/]"
            console.print(Panel(
                tool_info,
                title=f"[bold green]🔧 Tool Call[/]",
                border_style="green",
                padding=(0, 1),
            ))

        # Display result
        if step.tool_result:
            status = "✅" if step.tool_result.success else "❌"
            result_text = ""
            if step.tool_result.error:
                result_text = f"[red]{step.tool_result.error[:200]}[/]"
            elif step.tool_result.output:
                import json
                output_str = json.dumps(step.tool_result.output, default=str)[:300]
                result_text = f"[dim]{output_str}[/]"
            if result_text:
                console.print(Panel(
                    result_text,
                    title=f"{status} Result ({step.tool_result.duration_ms:.0f}ms)",
                    border_style="green" if step.tool_result.success else "red",
                    padding=(0, 1),
                ))

        # Display observation
        if step.observation and step.tool_call and step.tool_call.tool_name == "clarify":
            console.print(f"  [dim]💬 {step.observation}[/]")

        console.print()  # spacing between steps

    return await orchestrator.execute(
        task,
        clarification_callback=ask_user,
        progress_callback=on_progress,
    )


# =====================================================================
# Core command
# =====================================================================

@app.command()
def run(
    prompt: str,
    background: bool = typer.Option(False, "--background", help="Queue for daemon."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the plan without executing."),
    verbose: bool = typer.Option(False, "--verbose", help="Detailed step logging."),
    max_steps: int = typer.Option(50, "--max-steps", help="Max agentic loop iterations."),
    no_approval: bool = typer.Option(False, "--no-approval", help="Skip approval prompts (dangerous)."),
    no_interactive: bool = typer.Option(False, "--no-interactive", help="Disable interactive clarification."),
) -> None:
    """
    Run any task using natural language.

    The agent will:
    1. Analyze your task and ask clarifying questions if needed
    2. Create a detailed execution plan
    3. Execute the plan step by step, adapting in real-time
    4. Report results

    EXAMPLES:
        agent run "Search for best Python frameworks and summarize"
        agent run "Download videos from https://example.com"
        agent run "Go to https://linkedin.com and apply for ML Engineer jobs"
        agent run "Fill out the form at https://example.com/apply" --no-approval
        agent run "Scrape product data" --background
    """
    # Extract URL from prompt if present.
    extracted_url = extract_first_url(prompt)
    task = TaskRequest(
        kind=TaskKind.GENERAL, prompt=prompt, url=extracted_url,
        max_steps=max_steps, require_approval=not no_approval,
    )
    # Dry-run mode: show the plan without executing.
    if dry_run:
        rt = _runtime()
        plan = asyncio.run(rt.planner.build_plan(task))
        console.print(f"\n[bold cyan]Task Kind:[/] {plan.task.kind.value}")
        console.print(f"[bold cyan]Rationale:[/] {plan.rationale}")
        console.print("\n[bold cyan]Steps:[/]")
        for i, step in enumerate(plan.steps, 1):
            approval = " [yellow](requires approval)[/]" if step.requires_approval else ""
            console.print(f"  {i}. {step.name}: {step.description}{approval}")
        return
    # Background mode: enqueue for daemon processing.
    settings = AgentSettings()
    queued = maybe_enqueue(settings, task, background)
    if queued:
        console.print_json(data=queued)
        return
    # Interactive mode: execute with clarification and progress display.
    if not no_interactive:
        console.print(Panel(
            f"[bold white]{prompt}[/]",
            title="[bold magenta]🚀 Starting Intelligent Agent[/]",
            border_style="magenta",
            padding=(1, 2),
        ))
        console.print("[dim]The agent will plan, ask questions if needed, and execute your task.[/]\n")
        result = asyncio.run(execute_task_interactive(task))
        # Display final result — orchestrator wraps in {"result": {...}}
        inner = result.get("result", {}) if isinstance(result.get("result"), dict) else {}
        final_answer = inner.get("final_answer", result.get("error", "No answer produced."))
        status = inner.get("status", result.get("status", "unknown"))
        steps_taken = inner.get("steps_taken", 0)

        status_color = "green" if status == "completed" else "yellow" if status == "max_steps_reached" else "red"
        console.print(Panel(
            f"{final_answer}",
            title=f"[bold {status_color}]✨ Result ({status} in {steps_taken} steps)[/]",
            border_style=status_color,
            padding=(1, 2),
        ))
        return
    # Non-interactive mode: execute without live display.
    result = asyncio.run(execute_task(task))
    console.print_json(data=result)


# =====================================================================
# Form / Video / Scrape / Workflow (preserved)
# =====================================================================

@form_app.command("submit")
def form_submit(
    url: str = typer.Option(..., "--url"), count: int = typer.Option(1, "--count"),
    mode: FormInputMode = typer.Option(FormInputMode.SYNTHETIC, "--mode"),
    output: str | None = typer.Option(None, "--output"),
    csv_path: str | None = typer.Option(None, "--csv-path"),
    background: bool = typer.Option(False, "--background"),
) -> None:
    """Submit forms automatically. --mode synthetic generates fake data, --csv-path uses real data."""
    task = TaskRequest(kind=TaskKind.FORM_AUTOMATION, url=url, count=count, mode=mode, output_dir=output, metadata={"csv_path": csv_path} if csv_path else {})
    settings = AgentSettings()
    queued = maybe_enqueue(settings, task, background)
    if queued:
        console.print_json(data=queued); return
    result = asyncio.run(execute_task(task))
    console.print_json(data=result)


@video_app.command("fetch")
def video_fetch(
    url: str = typer.Option(..., "--url"), max_pages: int = typer.Option(1, "--max-pages"),
    download_dir: str | None = typer.Option(None, "--download-dir"),
    background: bool = typer.Option(False, "--background"),
) -> None:
    """Download videos from a web page. --max-pages controls BFS crawl depth."""
    task = TaskRequest(kind=TaskKind.VIDEO_DOWNLOAD, url=url, max_pages=max_pages, output_dir=download_dir)
    settings = AgentSettings()
    queued = maybe_enqueue(settings, task, background)
    if queued:
        console.print_json(data=queued); return
    result = asyncio.run(execute_task(task))
    console.print_json(data=result)


@scrape_app.command("run")
def scrape_run(
    prompt: str = typer.Option(..., "--prompt"),
    output_format: OutputFormat = typer.Option(OutputFormat.JSON, "--output-format"),
    limit: int = typer.Option(10, "--limit"),
    seed_url: list[str] = typer.Option([], "--seed-url"),
    background: bool = typer.Option(False, "--background"),
) -> None:
    """Scrape web pages and extract structured data. --seed-url for specific URLs, --prompt for search."""
    task = TaskRequest(kind=TaskKind.SCRAPING, prompt=prompt, output_format=output_format, limit=limit, seed_urls=seed_url)
    settings = AgentSettings()
    queued = maybe_enqueue(settings, task, background)
    if queued:
        console.print_json(data=queued); return
    result = asyncio.run(execute_task(task))
    console.print_json(data=result)


@workflow_app.command("run")
def workflow_run(
    file: str = typer.Option(..., "--file", help="Path to YAML workflow definition."),
    background: bool = typer.Option(False, "--background"),
) -> None:
    """Execute a YAML-defined workflow pipeline."""
    task = TaskRequest(kind=TaskKind.WORKFLOW, prompt=f"Execute workflow from {file}", metadata={"workflow_path": file})
    settings = AgentSettings()
    queued = maybe_enqueue(settings, task, background)
    if queued:
        console.print_json(data=queued); return
    result = asyncio.run(execute_task(task))
    console.print_json(data=result)


# =====================================================================
# Profile / Daemon (preserved)
# =====================================================================

@profile_app.command("init")
def profile_init() -> None:
    """Initialize the user profile with default structure and document directories."""
    rt = _runtime()
    path = rt.profile_memory.init_profile()
    console.print(f"Initialized profile at {path}")


@profile_app.command("index")
def profile_index() -> None:
    """Scan all documents and build an index with SHA-256 hashes."""
    rt = _runtime()
    payload = rt.profile_memory.index_documents()
    console.print_json(data=payload)


@daemon_app.command("start")
def daemon_start() -> None:
    """Start the background daemon process."""
    settings = AgentSettings(); ensure_agent_home(settings)
    # Launch daemon as a detached subprocess (no console window on Windows).
    subprocess.Popen([sys.executable, "-m", "agent.daemon_service"], cwd=str(Path.cwd()), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    console.print("Daemon start requested.")


@daemon_app.command("stop")
def daemon_stop() -> None:
    """Stop the background daemon by writing a stop signal file."""
    settings = AgentSettings(); ensure_agent_home(settings)
    # The daemon checks for this file every poll cycle.
    (settings.daemon_dir / "stop.signal").write_text("stop", encoding="utf-8")
    console.print("Daemon stop requested.")


@daemon_app.command("status")
def daemon_status_command() -> None:
    """Show the daemon's current status (PID, state, heartbeat)."""
    settings = AgentSettings()
    console.print_json(data=daemon_status(settings))


# =====================================================================
# Runs + Replay
# =====================================================================

@runs_app.command("list")
def runs_list(limit: int = typer.Option(25, "--limit")) -> None:
    """List recent agent runs in a formatted table."""
    rt = _runtime()
    rows = rt.repository.list_runs(limit=limit)
    table = Table(title="Agent runs")
    for col in ("run_id", "task_kind", "status", "created_at", "run_dir"):
        table.add_column(col)
    for row in rows:
        table.add_row(row["run_id"], row["task_kind"], row["status"], row["created_at"], row["run_dir"])
    console.print(table)


@runs_app.command("show")
def runs_show(run_id: str) -> None:
    """Show detailed information about a specific run."""
    rt = _runtime()
    row = rt.repository.get_run(run_id)
    if not row:
        raise typer.BadParameter(f"Run {run_id} not found.")
    console.print_json(data=row)


@runs_app.command("replay")
def runs_replay(run_id: str) -> None:
    """Replay a past run step by step with Rich formatting."""
    rt = _runtime()
    rt.replay.print_timeline(run_id)


@runs_app.command("timeline")
def runs_timeline(run_id: str) -> None:
    """Export a run timeline as JSON (for programmatic consumption)."""
    rt = _runtime()
    tl = rt.replay.timeline(run_id)
    console.print_json(data=tl)


# =====================================================================
# Approve / Reject
# =====================================================================

@app.command()
def approve(run_id: str) -> None:
    """Approve a pending approval request for a run."""
    settings = AgentSettings()
    approval_path = settings.runs_dir / run_id / "approval.json"
    if not approval_path.exists():
        raise typer.BadParameter(f"No approval file for {run_id}.")
    payload = json.loads(approval_path.read_text(encoding="utf-8"))
    payload["status"] = "approved"; payload["resolution_note"] = "Approved from CLI."
    write_json(approval_path, payload)
    console.print(f"Marked {run_id} as approved.")


@app.command()
def reject(run_id: str) -> None:
    """Reject a pending approval request for a run."""
    settings = AgentSettings()
    approval_path = settings.runs_dir / run_id / "approval.json"
    if not approval_path.exists():
        raise typer.BadParameter(f"No approval file for {run_id}.")
    payload = json.loads(approval_path.read_text(encoding="utf-8"))
    payload["status"] = "rejected"; payload["resolution_note"] = "Rejected from CLI."
    write_json(approval_path, payload)
    console.print(f"Marked {run_id} as rejected.")


# =====================================================================
# Tools
# =====================================================================

@app.command()
def tools() -> None:
    """List all available tools the agent can use."""
    from .tools import auto_discover, registry
    # auto_discover() imports all tool modules, triggering @register_tool decorators.
    auto_discover()
    table = Table(title="Available Tools")
    table.add_column("Name", style="cyan")
    table.add_column("Category")
    table.add_column("Risk", style="yellow")
    table.add_column("Approval")
    table.add_column("Description")
    for schema in registry.all_schemas():
        table.add_row(schema.name, schema.category, schema.risk_level.value,
                      "Yes" if schema.requires_approval else "", schema.description[:60])
    console.print(table)


# =====================================================================
# Plugins
# =====================================================================

@plugin_app.command("list")
def plugin_list() -> None:
    """List all discovered and loaded plugins."""
    rt = _runtime()
    plugins = rt.plugin_manager.list_plugins()
    if not plugins:
        console.print("[dim]No plugins found.[/dim]")
        console.print(f"Plugin directories: {', '.join(str(d) for d in rt.settings.get_plugin_dirs())}")
        return
    table = Table(title="Plugins")
    table.add_column("Name", style="cyan")
    table.add_column("Version")
    table.add_column("Source")
    table.add_column("Enabled")
    table.add_column("Description")
    for p in plugins:
        table.add_row(p["name"], p["version"], p["source"],
                      "Yes" if p["enabled"] else f"No {p.get('error', '')}", p.get("description", ""))
    console.print(table)


@plugin_app.command("discover")
def plugin_discover() -> None:
    """Show all discoverable plugins without loading them."""
    rt = _runtime()
    found = rt.plugin_manager.discover_all()
    for info in found:
        console.print(f"  {info.name} ({info.source}): {info.module_name}")
    console.print(f"\nTotal: {len(found)} plugins discovered.")


# =====================================================================
# Metrics
# =====================================================================

@metrics_app.command("dashboard")
def metrics_dashboard() -> None:
    """Show the aggregate metrics dashboard (all runs, all tools)."""
    rt = _runtime()
    dashboard = rt.metrics.export_dashboard()
    console.print_json(data=dashboard)


@metrics_app.command("run")
def metrics_run(run_id: str) -> None:
    """Show metrics for a specific run (tool calls, durations, success rates)."""
    settings = AgentSettings()
    metrics_path = settings.metrics_dir / f"{run_id}.json"
    if not metrics_path.exists():
        raise typer.BadParameter(f"No metrics found for {run_id}.")
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    console.print_json(data=data)


# =====================================================================
# Hooks
# =====================================================================

@app.command()
def hooks_list() -> None:
    """List all registered lifecycle hooks."""
    from .hooks import hooks as hook_reg
    entries = hook_reg.list_hooks()
    if not entries:
        console.print("[dim]No hooks registered.[/dim]")
        return
    table = Table(title="Registered Hooks")
    table.add_column("Event", style="cyan")
    table.add_column("Name")
    table.add_column("Priority")
    table.add_column("Function")
    for h in entries:
        table.add_row(h["event"], h["name"], str(h["priority"]), h["function"])
    console.print(table)


# =====================================================================
# Audit
# =====================================================================

@app.command()
def audit(limit: int = typer.Option(50, "--limit")) -> None:
    """Show recent security audit log entries (approval decisions, tool calls)."""
    rt = _runtime()
    entries = rt.audit_log.read_recent(limit=limit)
    if not entries:
        console.print("[dim]No audit entries.[/dim]")
        return
    table = Table(title=f"Audit Log (last {limit})")
    table.add_column("Time", width=20)
    table.add_column("Event")
    table.add_column("Details")
    for entry in entries:
        ts = entry.get("timestamp", "")[:19]
        event = entry.get("event_type", "")
        # Exclude metadata fields from the details column.
        details = {k: v for k, v in entry.items() if k not in ("timestamp", "event_type", "pid")}
        table.add_row(ts, event, json.dumps(details, default=str)[:100])
    console.print(table)


# Entry point: run the CLI with 'python -m agent' or 'agent' command.
if __name__ == "__main__":
    app()


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Typer CLI with ~30 commands organized into 9 sub-command groups.
#   2. asyncio.run() bridges sync CLI code with async service code.
#   3. Sub-apps create command groups (agent form submit, agent video fetch).
#   4. Rich Console/Table for formatted, color-coded terminal output.
#   5. maybe_enqueue() enables background execution via daemon.
#
# HOW IT FITS THE BIGPER SYSTEM:
#   cli.py is the user-facing entry point. It creates the runtime,
#   builds the orchestrator, and dispatches tasks. All user interaction
#   starts here.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add interactive mode (agent interactive).
#   - Add command aliases (agent r for agent run).
#   - Add shell completion support.
#   - Add progress bars for long-running tasks.
# =============================================================================
