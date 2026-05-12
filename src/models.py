"""
=============================================================================
models.py — Shared Data Models and Type Definitions
=============================================================================

ROLE IN THE SYSTEM:
    This module defines the ENTIRE type system for the agent. Every piece
    of data that flows between modules is modeled here as a Pydantic model
    or enum. It is the "shared language" of the codebase.

    Think of this as the "schema" for the system — if it's not defined here,
    it doesn't exist in the agent's world.

WHAT'S DEFINED HERE:
    - Enums: TaskKind, RunStatus, ApprovalStatus, RiskLevel, ArtifactKind,
      EventLevel, FormInputMode, OutputFormat, StepStatus
    - Data models: TaskRequest, ExecutionPlan, RunContext, ToolSchema,
      ToolCall, ToolResult, AgentStep, AgentMemory, and more
    - A UTC timestamp helper (utc_now)

INTERACTIONS WITH OTHER MODULES:
    - EVERY module imports from models.py. It's the most-imported file.
    - cli.py: Creates TaskRequest objects from CLI arguments.
    - orchestrator.py: Manages RunContext lifecycle and status transitions.
    - agentic_loop.py: Uses AgentStep, AgentMemory, ToolCall, ToolResult.
    - storage.py: Persists RunContext, ArtifactManifest, ApprovalCheckpoint.
    - tools/__init__.py: Uses ToolSchema, ToolParameter for tool registration.

LEARNING NOTES:
    - Pydantic v2 provides runtime type validation — invalid data raises
      ValidationError at the boundary, not deep in business logic.
    - Enums with `str` mixin (str, Enum) are JSON-serializable by default.
    - Field(default_factory=...) defers default creation to avoid mutable
      default pitfalls (a classic Python gotcha with lists/dicts).
=============================================================================
"""

from __future__ import annotations
# Postponed annotation evaluation — allows modern type syntax and
# forward references without string quotes.

from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
# Pydantic v2: provides data validation, serialization, and schema
# generation. BaseModel is the foundation — every data class inherits from it.
# Field() provides metadata, defaults, and validation constraints.


def utc_now() -> datetime:
    """
    Get the current UTC datetime.

    WHY A HELPER?
        1. Consistency: every timestamp in the system uses the same format.
        2. Testability: this can be mocked to freeze time in tests.
        3. Explicit UTC: prevents timezone-naive datetimes (a common bug).

    LEARNING NOTE:
        datetime.now(UTC) requires Python 3.11+. In older versions, you'd
        use datetime.utcnow() which returns a naive datetime (no timezone
        info) — a notorious source of bugs.
    """
    return datetime.now(UTC)


# =========================================================================
# Enums — Type-Safe Constants
# =========================================================================
# Enums restrict values to a fixed set, preventing typos and invalid states.
# `str, Enum` mixin makes them JSON-serializable and comparable to strings:
#   TaskKind.GENERAL == "general"  →  True
#
# WHY ENUMS OVER STRING CONSTANTS?
#   1. IDE autocomplete and type checking.
#   2. Impossible to use an invalid value (Pydantic validates).
#   3. Refactoring is safe — rename an enum member and all references update.


class TaskKind(str, Enum):
    """
    The 10 categories of tasks the agent can handle.

    The orchestrator uses this to route tasks to the appropriate handler:
    - FORM_AUTOMATION → FormAutomationService
    - VIDEO_DOWNLOAD  → VideoDownloadService
    - SCRAPING        → ScrapingService
    - WORKFLOW        → WorkflowEngine
    - Everything else → AgenticLoop (the LLM figures it out)

    DESIGN NOTE:
        GENERAL is the catch-all. When the planner can't classify a task
        confidently, it defaults to GENERAL and lets the agentic loop
        (LLM-driven) handle it. This is the "fallback to intelligence"
        pattern — use heuristics when possible, AI when necessary.
    """
    FORM_AUTOMATION = "form_automation"
    VIDEO_DOWNLOAD = "video_download"
    SCRAPING = "scraping"
    GENERAL = "general"
    API_REQUEST = "api_request"
    CODE_EXECUTION = "code_execution"
    EMAIL = "email"
    DATA_TRANSFORM = "data_transform"
    FILE_MANAGEMENT = "file_management"
    WORKFLOW = "workflow"
    JOB_APPLICATION = "job_application"
    RESEARCH = "research"


class RunStatus(str, Enum):
    """
    Lifecycle states for a task run.

    STATE MACHINE:
        PENDING → RUNNING → SUCCEEDED
                         → FAILED
                         → PARTIALLY_SUCCEEDED
                         → WAITING_APPROVAL → APPROVED → RUNNING (continued)
                                                     → REJECTED
                         → CANCELLED
                         → TIMED_OUT

    WHY SO MANY STATES?
        Production systems need granular status for:
        1. UI display (show users what's happening).
        2. Retry logic (only retry FAILED, not REJECTED).
        3. Metrics (count PARTIALLY_SUCCEEDED separately).
        4. Debugging (TIMED_OUT vs FAILED tells different stories).
    """
    PENDING = "pending"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    PARTIALLY_SUCCEEDED = "partially_succeeded"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class ApprovalStatus(str, Enum):
    """
    Status of an individual approval request.

    Separate from RunStatus because a single run can have MULTIPLE
    approval checkpoints (e.g., "approve this URL?" then "approve this
    download?"). Each checkpoint tracks its own approval lifecycle.
    """
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    AUTO_APPROVED = "auto_approved"
    # AUTO_APPROVED: low-risk actions can bypass human approval when
    # auto_approve_low_risk is enabled in settings.
    TIMED_OUT = "timed_out"


class RiskLevel(str, Enum):
    """
    Risk classification for actions the agent wants to take.

    Used by the approval gate to decide:
    - LOW: Auto-approve if configured (reading pages, extracting text)
    - MEDIUM: Prompt user (filling forms, navigating to new sites)
    - HIGH: Always prompt, show warning (submitting forms, downloading)
    - CRITICAL: Always prompt, require explicit confirmation (sending emails,
      running code, making API calls)

    SECURITY DESIGN:
        Risk levels are assigned at tool registration time (in @register_tool).
        The approval gate enforces them — tools cannot override their own
        risk level. This is the "principle of least privilege" applied to
        an AI agent.
    """
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ArtifactKind(str, Enum):
    """
    Types of artifacts the agent produces during a run.

    Artifacts are files stored in the run's directory:
    - screenshots/: SCREENSHOT artifacts
    - dom/: DOM snapshots
    - network/: HAR files, request/response logs
    - downloads/: Downloaded files
    - exports/: CSV/JSON datasets

    WHY TRACK ARTIFACTS?
        1. Reproducibility: re-examine what the agent saw/did.
        2. Audit trail: evidence for compliance.
        3. User access: "show me the screenshot of step 3."
    """
    SCREENSHOT = "screenshot"
    DOM = "dom"
    NETWORK = "network"
    DOWNLOAD = "download"
    EXPORT = "export"
    LOG = "log"
    CODE = "code"
    EMAIL_DRAFT = "email_draft"
    API_RESPONSE = "api_response"
    OTHER = "other"


class EventLevel(str, Enum):
    """
    Severity levels for log events, mirroring Python's logging levels.

    Used by RunLogger to categorize events for filtering and alerting.
    """
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class FormInputMode(str, Enum):
    """
    How form fields should be filled:

    - SYNTHETIC: Generate fake data using Faker (for testing forms).
    - PROFILE: Use data from the user's saved profile (real info).
    - CSV: Load data from a CSV file (bulk submissions).

    This controls the FormAutomationService's data source strategy.
    """
    SYNTHETIC = "synthetic"
    PROFILE = "profile"
    CSV = "csv"


class OutputFormat(str, Enum):
    """
    Supported export formats for scraped/form data.

    Used by scrape_tools.py and form_tools.py when exporting datasets.
    """
    JSON = "json"
    CSV = "csv"
    EXCEL = "excel"
    MARKDOWN = "markdown"


class StepStatus(str, Enum):
    """
    Lifecycle states for individual execution steps within a plan.

    Similar to RunStatus but scoped to a single step. Used by the
    workflow engine and planner to track step-level progress.
    """
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    WAITING_APPROVAL = "waiting_approval"


# =========================================================================
# Data Models — The Core Types
# =========================================================================
# Each model represents a discrete concept in the system. Pydantic validates
# all fields at construction time, catching type errors early.


class ToolEvent(BaseModel):
    """
    A single log event emitted during tool execution.

    Used by RunLogger to record what happened at each step. Events are
    written to JSONL files for post-run analysis and replay.

    Fields:
        timestamp: When the event occurred (auto-set to utc_now).
        level: Severity (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        event_type: A machine-readable event name (e.g., "tool_started",
                    "tool_completed", "approval_requested").
        message: Human-readable description.
        details: Arbitrary key-value data for structured logging.
    """
    timestamp: datetime = Field(default_factory=utc_now)
    level: EventLevel = EventLevel.INFO
    event_type: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ArtifactManifest(BaseModel):
    """
    Metadata about an artifact file produced during a run.

    Stored in the SQLite database AND written as a JSON sidecar file
    next to the artifact. This dual-storage pattern ensures:
    1. Fast querying via SQL (e.g., "all screenshots from run X").
    2. Artifact portability (manifest travels with the file).

    Fields:
        artifact_id: Unique identifier (e.g., "art_a1b2c3d4e5f6").
        kind: What type of artifact (screenshot, download, etc.).
        path: Relative path from the run directory.
        created_at: Timestamp.
        metadata: Arbitrary metadata (file size, content type, etc.).
    """
    artifact_id: str
    kind: ArtifactKind
    path: str
    created_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ApprovalCheckpoint(BaseModel):
    """
    Represents a point where the agent must ask for human approval.

    APPROVAL FLOW:
        1. Agent wants to perform a risky action.
        2. ApprovalCheckpoint is created with status=PENDING.
        3. User sees a Rich panel with risk level and evidence.
        4. User approves/rejects (or timeout auto-rejects).
        5. Status is updated and recorded in the audit log.

    Fields:
        run_id: Which run this checkpoint belongs to.
        step: Description of the step requiring approval.
        action_summary: What the agent wants to do (human-readable).
        target: URL or resource being acted upon.
        risk_level: How dangerous this action is.
        evidence: Supporting data (e.g., the form data to submit).
        status: Current approval state.
        requested_at: When approval was requested.
        resolved_at: When the user responded (None if pending).
        resolution_note: User's note (e.g., "approved because...").
    """
    run_id: str
    step: str
    action_summary: str
    target: str | None = None
    risk_level: RiskLevel = RiskLevel.MEDIUM
    evidence: dict[str, Any] = Field(default_factory=dict)
    status: ApprovalStatus = ApprovalStatus.PENDING
    requested_at: datetime = Field(default_factory=utc_now)
    resolved_at: datetime | None = None
    resolution_note: str | None = None


class SubmissionRecord(BaseModel):
    """
    Record of a form submission attempt.

    Created by FormAutomationService after each form submission.
    Used for audit trails and export (JSON/CSV).

    Fields:
        record_id: Unique identifier.
        submitted_at: When the submission happened.
        values: The form data that was submitted.
        success: Whether the submission succeeded.
        response_url: URL after submission (e.g., thank-you page).
        message: Error or success message.
    """
    record_id: str
    submitted_at: datetime = Field(default_factory=utc_now)
    values: dict[str, Any]
    success: bool
    response_url: str | None = None
    message: str | None = None


class DownloadRecord(BaseModel):
    """
    Record of a file download.

    Created by VideoDownloadService. Includes a SHA-256 hash for
    deduplication — if the same file is downloaded twice, the hash
    will match and the duplicate can be detected.

    Fields:
        record_id: Unique identifier.
        source_page: URL of the page containing the download link.
        media_url: Direct URL of the downloaded file.
        filename: Local filename (extracted from URL or Content-Disposition).
        status: Download outcome ("completed", "failed", "duplicate").
        sha256: Content hash for deduplication.
        file_size: Size in bytes.
        downloaded_at: Timestamp.
        message: Error or status message.
    """
    record_id: str
    source_page: str
    media_url: str
    filename: str
    status: str
    sha256: str | None = None
    file_size: int | None = None
    downloaded_at: datetime = Field(default_factory=utc_now)
    message: str | None = None


class ScrapeRecord(BaseModel):
    """
    Record of a single scraped data item.

    Created by ScrapingService for each page/item processed.
    Contains the extracted fields (title, price, description, etc.).

    Fields:
        record_id: Unique identifier.
        source_url: The URL that was scraped.
        fields: Extracted data as key-value pairs.
        scraped_at: Timestamp.
    """
    record_id: str
    source_url: str
    fields: dict[str, Any]
    scraped_at: datetime = Field(default_factory=utc_now)


class TaskRequest(BaseModel):
    """
    The input specification for a task — what the user wants the agent to do.

    This is the "contract" between the CLI and the orchestrator. The CLI
    creates a TaskRequest from user input, and the orchestrator processes it.

    Fields:
        kind: What type of task (determines routing).
        prompt: Natural language instruction (for the agentic loop).
        url: Target URL (for browser-based tasks).
        count: Number of items to process (forms to fill, videos to download).
        mode: How to fill forms (synthetic, profile, CSV).
        output_dir: Where to save results (default: auto-generated).
        output_format: Export format (JSON, CSV, etc.).
        limit: Max items to scrape/process.
        max_pages: Max pages to crawl.
        seed_urls: Starting URLs for scraping tasks.
        metadata: Arbitrary user-provided metadata.
        max_steps: Max agentic loop iterations (prevents runaway loops).
        timeout: Max duration in seconds (prevents hanging).
        require_approval: Whether to require human approval for risky actions.

    DESIGN NOTE:
        Most fields have sensible defaults. A minimal request just needs
        `kind` and either `prompt` or `url`. This makes the CLI simple
        while supporting complex configurations.
    """
    kind: TaskKind
    prompt: str | None = None
    url: str | None = None
    count: int = 1
    mode: FormInputMode = FormInputMode.SYNTHETIC
    output_dir: str | None = None
    output_format: OutputFormat = OutputFormat.JSON
    limit: int = 10
    max_pages: int = 1
    seed_urls: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    max_steps: int = 50
    timeout: float = 600.0
    require_approval: bool = True
    clarification_answers: list[str] = Field(default_factory=list)


class ExecutionStep(BaseModel):
    """
    A single step within an execution plan.

    The planner breaks tasks into steps. Each step has a name, description,
    risk level, and tracking fields for execution status.

    Fields:
        name: Short identifier (e.g., "navigate_to_form").
        description: What this step does (human-readable).
        requires_approval: Whether this step needs human approval.
        risk_level: How risky this step is.
        status: Current execution status.
        result: Output data from this step.
        error: Error message if the step failed.
        started_at: When execution began.
        completed_at: When execution finished.
    """
    name: str
    description: str
    requires_approval: bool = False
    risk_level: RiskLevel = RiskLevel.LOW
    status: StepStatus = StepStatus.PENDING
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


class ExecutionPlan(BaseModel):
    """
    A complete plan for executing a task, consisting of ordered steps.

    Created by TaskPlanner before execution begins. The orchestrator
    follows this plan, executing each step in order.

    Fields:
        task: The original task request.
        rationale: Why this plan was chosen (for transparency/debugging).
        steps: Ordered list of execution steps.
    """
    task: TaskRequest
    rationale: str
    steps: list[ExecutionStep]


class RunContext(BaseModel):
    """
    The runtime context for a single task run — the "state envelope."

    This is THE most important model in the system. It carries everything
    needed to execute and track a run: the task, status, directories, and
    metadata. It's passed to every subsystem.

    Fields:
        run_id: Unique identifier for this run.
        task: The original task request.
        status: Current run status.
        created_at: When the run was created.
        updated_at: Last status change timestamp.
        run_dir: Root directory for this run's data.
        artifacts_dir: Where artifact files are stored.
        screenshots_dir: Where screenshots are saved.
        dom_dir: Where DOM snapshots are saved.
        network_dir: Where network logs are saved.
        exports_dir: Where exported data is saved.
        metadata: Arbitrary runtime metadata.

    DESIGN NOTE:
        RunContext stores directory paths as strings (not Path objects)
        because Pydantic serializes them to JSON for storage. The
        `run_path` property converts back to Path when needed.
    """
    run_id: str
    task: TaskRequest
    status: RunStatus = RunStatus.PENDING
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    run_dir: str
    artifacts_dir: str
    screenshots_dir: str
    dom_dir: str
    network_dir: str
    exports_dir: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def run_path(self) -> Path:
        """Convert the string run_dir back to a Path object for file operations."""
        return Path(self.run_dir)


# ---------------------------------------------------------------------------
# Tool System schemas
# ---------------------------------------------------------------------------
# These models define the tool registration and invocation protocol.
# The agentic loop uses these to understand what tools are available,
# what arguments they expect, and what they return.


class ToolParameter(BaseModel):
    """
    Describes a single parameter that a tool accepts.

    Used by the tool registry to build schemas for the LLM. The agentic
    loop includes these descriptions in the system prompt so the LLM
    knows how to call each tool correctly.

    Fields:
        name: Parameter name (e.g., "url", "selector", "text").
        description: What this parameter does (shown to the LLM).
        type: Data type ("string", "integer", "boolean", etc.).
        required: Whether this parameter must be provided.
        default: Default value if not provided.
        choices: Valid values (for enum-like parameters).

    LEARNING NOTE:
        Good parameter descriptions are CRITICAL for agentic systems.
        The LLM uses these to decide what to pass. Vague descriptions
        lead to incorrect tool calls.
    """
    name: str
    description: str
    type: str = "string"
    required: bool = True
    default: Any = None
    choices: list[str] = Field(default_factory=list)


class ToolSchema(BaseModel):
    """
    Complete description of a tool that the agentic loop can invoke.

    This is the "interface contract" for a tool. It tells the LLM:
    - What the tool does (name, description)
    - What arguments it takes (parameters)
    - How risky it is (risk_level, requires_approval)
    - What category it belongs to (category)

    Fields:
        name: Unique tool identifier (e.g., "browse_navigate").
        description: What the tool does (shown to the LLM).
        parameters: List of parameter descriptions.
        risk_level: How risky this tool is.
        requires_approval: Whether the approval gate is needed.
        category: Grouping for display (e.g., "browse", "scrape").

    PRODUCTION INSIGHT:
        The quality of tool descriptions directly impacts the LLM's
        ability to use tools correctly. This is the "API documentation"
        for the AI — treat it with the same care as human-facing docs.
    """
    name: str
    description: str
    parameters: list[ToolParameter] = Field(default_factory=list)
    risk_level: RiskLevel = RiskLevel.LOW
    requires_approval: bool = False
    category: str = "general"


class ToolCall(BaseModel):
    """
    A single tool invocation requested by the agentic loop.

    When the LLM decides to use a tool, it outputs a ToolCall specifying
    which tool to invoke and with what arguments.

    Fields:
        tool_name: The tool to call (must match a registered tool name).
        arguments: Key-value arguments to pass to the tool.
        reasoning: Why the LLM chose this tool (for transparency).
    """
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""


class ToolResult(BaseModel):
    """
    The result of executing a tool call.

    Returned by the tool registry after executing a tool. Contains
    the output, success status, and any artifacts produced.

    Fields:
        tool_name: Which tool was called.
        success: Whether the execution succeeded.
        output: The tool's return value (any type).
        error: Error message if failed.
        artifacts: List of artifact paths produced.
        duration_ms: How long the execution took (for metrics).
    """
    tool_name: str
    success: bool
    output: Any = None
    error: str | None = None
    artifacts: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0


class AgentStep(BaseModel):
    """
    A single iteration in the ReAct (Reason + Act) agentic loop.

    Each step captures the full think-act-observe cycle:
    1. THOUGHT: The LLM's reasoning about what to do next.
    2. TOOL_CALL: The tool invocation the LLM decided on.
    3. TOOL_RESULT: The outcome of executing that tool.
    4. OBSERVATION: The LLM's interpretation of the result.

    This creates a complete audit trail of the agent's decision-making.

    Fields:
        step_number: Sequential step number (1, 2, 3...).
        thought: The LLM's reasoning ("I need to navigate to...").
        tool_call: What tool was called (None if LLM decided to finish).
        tool_result: The tool's response (None if no tool was called).
        observation: The LLM's interpretation of the result.
        timestamp: When this step occurred.
    """
    step_number: int
    thought: str = ""
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None
    observation: str = ""
    timestamp: datetime = Field(default_factory=utc_now)


class AgentMemory(BaseModel):
    """
    Rolling context for the agentic loop — the agent's "working memory."

    This accumulates as the loop progresses, carrying:
    - The original objective
    - All steps taken so far
    - The final answer (when complete)
    - Current status

    The agentic loop serializes this into the system prompt for the LLM,
    giving it full context of what's been done.

    Fields:
        objective: The original task description.
        steps: All steps taken so far (grows each iteration).
        final_answer: The agent's final response (set when done).
        status: "running", "completed", or "failed".
        max_steps: Safety limit to prevent infinite loops.

    PRODUCTION INSIGHT:
        This is the "context window management" challenge. As steps
        accumulate, the serialized memory grows. Long-running tasks
        may need summarization or truncation to fit within the LLM's
        context window. The current implementation sends full history,
        which works for tasks under ~25 steps.
    """
    objective: str
    steps: list[AgentStep] = Field(default_factory=list)
    final_answer: str | None = None
    status: str = "running"
    max_steps: int = 50
    plan: list[str] = Field(default_factory=list)
    clarifications_asked: int = 0



class ClarificationRequest(BaseModel):
    """
    A structured question the agent asks the user for clarification.

    When the agent encounters ambiguity in a task, it generates one or
    more ClarificationRequests. These are presented to the user before
    or during execution.

    Fields:
        question: The question to ask the user.
        context: Why this question matters (shown to the user).
        suggestions: Suggested answers (e.g., ['yes', 'no'] for binary questions).
        required: Whether an answer is required to proceed.
    """
    question: str
    context: str = ""
    suggestions: list[str] = Field(default_factory=list)
    required: bool = True


class AgentPlan(BaseModel):
    """
    A structured multi-step plan the agent creates before executing.

    The LLM generates this plan after analyzing the task and any
    clarification answers. It serves as the "roadmap" for execution.

    Fields:
        goal: The high-level goal of the plan.
        steps: Ordered list of PlanStep objects for granular tracking.
        estimated_complexity: How complex the task is (low/medium/high).
        tools_needed: List of tool names likely needed.
        risks: Potential risks or failure points.
    """
    goal: str
    steps: list["PlanStep"] = Field(default_factory=list)
    estimated_complexity: str = "medium"
    tools_needed: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)

    @property
    def current_step_index(self) -> int:
        """Return the index of the first non-completed step."""
        for i, step in enumerate(self.steps):
            if step.status in ("pending", "in_progress"):
                return i
        return len(self.steps)

    @property
    def progress_summary(self) -> str:
        """Human-readable progress: '3/7 steps completed'."""
        done = sum(1 for s in self.steps if s.status == "completed")
        return f"{done}/{len(self.steps)} steps completed"

    def mark_step(self, index: int, status: str) -> None:
        """Update a step's status by index."""
        if 0 <= index < len(self.steps):
            self.steps[index].status = status


class PlanStep(BaseModel):
    """
    A single step within an AgentPlan with status tracking.

    Fields:
        description: What this step accomplishes.
        status: One of 'pending', 'in_progress', 'completed', 'failed', 'skipped'.
        tool_hint: Suggested tool name to use for this step (optional).
        result_summary: Brief summary of what happened when this step ran.
    """
    description: str
    status: str = "pending"
    tool_hint: str | None = None
    result_summary: str = ""


class ReflectionResult(BaseModel):
    """
    Self-evaluation checkpoint produced every N steps.

    The agent pauses to assess its own progress and adjust course.
    This prevents the agent from going in circles or wasting steps.

    Fields:
        progress_summary: What has been accomplished so far.
        remaining_work: What still needs to be done.
        on_track: Whether the agent believes it's making progress.
        course_correction: Any changes to the plan or approach.
        stuck_detected: Whether the agent detects it's stuck in a loop.
    """
    progress_summary: str = ""
    remaining_work: str = ""
    on_track: bool = True
    course_correction: str = ""
    stuck_detected: bool = False


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. This module is the "type backbone" — every data structure in the
#      system is defined here as a Pydantic model or enum.
#   2. Pydantic provides runtime validation: invalid data fails at
#      construction time, not deep in business logic.
#   3. Enums with (str, Enum) are JSON-serializable and self-documenting.
#   4. Field(default_factory=...) prevents the mutable default pitfall.
#   5. The tool system models (ToolSchema, ToolCall, ToolResult) form the
#      "API contract" between the LLM and the tool layer.
#   6. ClarificationRequest and AgentPlan enable intelligent planning
#      and mid-task clarification for complex workflows.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   This is the foundation that all other modules build on. The flow is:
#   CLI → TaskRequest → Orchestrator → RunContext → AgenticLoop →
#   AgentStep (with ToolCall/ToolResult) → AgentMemory
#
# DESIGN PATTERNS TO NOTICE:
#   - Domain-Driven Design: models map 1:1 to domain concepts.
#   - Value Objects: enums and models are immutable by convention.
#   - Schema as Documentation: field names and descriptions tell the story.
# =============================================================================
