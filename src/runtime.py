"""
=============================================================================
runtime.py — Composition Root: Wires All Subsystems Together
=============================================================================

ROLE IN THE SYSTEM:
    This module is the COMPOSITION ROOT — the single place where all
    subsystems are instantiated and wired together. It follows the
    "Composition Root" pattern from Dependency Injection:

    The AgentRuntime class creates:
    - Database (RunRepository)
    - User profile (ProfileMemory)
    - LLM routing (ModelRouter)
    - Task planning (TaskPlanner)
    - Artifact storage (ArtifactStore)
    - Security (AuditLog, SecuritySandbox, ApprovalGate)
    - Observability (MetricsCollector, RunReplay)
    - Extensibility (HookRegistry, PluginManager)
    - Logging (RunLogger factory)

    It then provides these to the orchestrator and CLI.

ARCHITECTURE PATTERN:
    This is the "Poor Man's DI" pattern — instead of a DI container
    (like dependency-injector or Spring), we manually wire dependencies
    in one place. The trade-off is simplicity vs. flexibility:
    - Simple: No framework, easy to understand.
    - Rigid: Changing wiring requires editing this file.

INTERACTIONS WITH OTHER MODULES:
    - cli.py: Creates AgentRuntime and passes it to AgentOrchestrator.
    - orchestrator.py: Receives AgentRuntime and accesses all subsystems.
    - Every other module: Receives its dependencies from AgentRuntime.

LEARNING NOTES:
    - The composition root pattern ensures all dependencies are visible
      in one place — no hidden singletons or global state (except hooks).
    - `ensure_agent_home()` creates all directories before anything else.
    - Plugins are loaded at startup so hooks are registered before any
      task execution begins.
=============================================================================
"""

from __future__ import annotations

from pathlib import Path

# Import all subsystems that need to be wired together.
from .approval import ApprovalGate
from .artifact_store import ArtifactStore
from .config import AgentSettings, ensure_agent_home
from .hooks import hooks
from .logging_config import setup_logging
from .memory_store import MemoryStore
from .metrics import MetricsCollector
from .model_router import ModelRouter
from .planner import TaskPlanner
from .plugin_manager import PluginManager
from .profile_memory import ProfileMemory
from .replay import RunReplay
from .run_logger import RunLogger
from .sandbox import AuditLog, SandboxConfig, SecuritySandbox
from .storage import RunRepository


class AgentRuntime:
    """
    Composition root — instantiates and wires all subsystems.

    USAGE:
        runtime = AgentRuntime()  # Uses .env for settings
        runtime = AgentRuntime(settings)  # Uses provided settings

        # Then pass to orchestrator:
        orchestrator = AgentOrchestrator(runtime)
        result = await orchestrator.execute(task)

    DESIGN:
        The constructor follows a specific order:
        1. Settings (from .env or provided)
        2. Directory creation (ensure_agent_home)
        3. Logging (so all subsequent init can log)
        4. Core services (database, profile, model router)
        5. Security (sandbox, approval gate)
        6. Observability (metrics, replay)
        7. Extensibility (hooks, plugins)

        This order matters because later subsystems may depend on earlier
        ones (e.g., sandbox depends on settings, plugins depend on hooks).
    """

    def __init__(self, settings: AgentSettings | None = None):
        """
        Initialize all subsystems.

        Args:
            settings: Optional AgentSettings. If None, loads from .env.
        """
        # Step 1: Load configuration.
        self.settings = settings or AgentSettings()

        # Step 2: Create all required directories.
        # This must happen before anything tries to write files.
        ensure_agent_home(self.settings)

        # Step 3: Set up logging so all subsequent initialization can log.
        setup_logging(
            level=self.settings.log_level,
            log_dir=self.settings.logs_dir,
        )

        # Step 4: Core services — the "foundation" of the system.
        self.repository = RunRepository(self.settings.database_path)
        # RunRepository creates the SQLite database and tables on init.
        self.profile_memory = ProfileMemory(self.settings)
        # ProfileMemory loads the user's YAML profile and document index.
        self.model_router = ModelRouter(self.settings)
        # ModelRouter configures LLM providers with failover.
        self.planner = TaskPlanner(self.model_router)
        # TaskPlanner uses the model router for LLM-based classification.
        self.artifact_store = ArtifactStore(self.repository)
        # ArtifactStore registers artifacts in the database.
        self.memory = MemoryStore(self.settings.agent_home / "memory")
        # MemoryStore provides cross-run persistent memory.

        # Step 5: Security — sandbox, audit log, approval gate.
        self.audit_log = AuditLog(self.settings.audit_log_path)
        # Immutable append-only log for security events.
        sandbox_config = SandboxConfig(
            allowed_domains=self.settings.get_allowed_domains(),
            blocked_domains=self.settings.get_blocked_domains(),
            allowed_write_paths=[self.settings.agent_home],
            max_download_size_mb=self.settings.max_download_size_mb,
            max_run_duration_s=self.settings.max_run_duration_s,
            max_concurrent_browsers=self.settings.max_concurrent_browsers,
            max_prompt_length=self.settings.max_prompt_length,
        )
        self.sandbox = SecuritySandbox(sandbox_config, self.settings.agent_home)
        # SecuritySandbox validates URLs, files, commands, and prompts.
        self.approval_gate = ApprovalGate(
            self.repository,
            audit_log=self.audit_log,
            auto_approve_low_risk=self.settings.auto_approve_low_risk,
            timeout_seconds=self.settings.approval_timeout_seconds,
        )
        # ApprovalGate prompts users for approval of risky actions.

        # Step 6: Observability — metrics and replay.
        self.metrics = MetricsCollector(self.settings.metrics_dir)
        # MetricsCollector tracks per-run and per-tool performance.
        self.replay = RunReplay(self.settings, self.repository)
        # RunReplay reconstructs past runs as navigable timelines.

        # Step 7: Extensibility — hooks and plugins.
        self.hooks = hooks
        # Global hook registry (singleton from hooks.py).
        self.plugin_manager = PluginManager(self.settings, self.hooks)
        self.plugin_manager.load_all()
        # Plugins are loaded at startup so their hooks are registered
        # before any task execution begins.

    def build_logger(self, run_dir: Path) -> RunLogger:
        """
        Create a RunLogger for a specific run directory.

        Each run gets its own logger with four JSONL output files:
        - events.jsonl: all events (the complete audit trail)
        - tool_calls.jsonl: tool-specific records
        - stdout.log: human-readable output
        - errors.log: filtered errors

        Args:
            run_dir: The run's directory (e.g., .agent-home/runs/run_abc).

        Returns:
            A configured RunLogger instance.
        """
        return RunLogger(
            events_path=run_dir / "events.jsonl",
            tool_calls_path=run_dir / "tool_calls.jsonl",
            stdout_path=run_dir / "stdout.log",
            errors_path=run_dir / "errors.log",
        )


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. This is the Composition Root — the single place where all subsystems
#      are instantiated and wired together.
#   2. The initialization order matters: settings → directories → logging
#      → core services → security → observability → extensibility.
#   3. All dependencies are explicit — no hidden globals or singletons
#      (except the hooks registry).
#   4. The build_logger() factory creates per-run loggers with consistent
#      file paths.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   cli.py creates AgentRuntime → passes to AgentOrchestrator → orchestrator
#   accesses all subsystems through runtime. This is the "service locator"
#   pattern — runtime is the central registry of all services.
#
# IMPROVEMENT SUGGESTIONS:
#   - Consider async initialization for components that do I/O (plugins).
#   - Add health checks (e.g., verify DB connection, check API keys).
#   - Consider lazy initialization for expensive components (browser).
#   - Add startup logging (which components initialized successfully).
# =============================================================================
