"""
=============================================================================
config.py — Centralized Configuration via Environment Variables
=============================================================================

ROLE IN THE SYSTEM:
    This module defines the single source of truth for all configuration.
    Every setting the agent needs — API keys, paths, security limits,
    browser options, email credentials — is loaded here from environment
    variables (or a .env file).

    The `AgentSettings` class is used by nearly every module in the system.
    It's injected into the runtime and passed to subsystems via the
    RunContext or direct constructor injection.

ARCHITECTURE PATTERN:
    This follows the "12-Factor App" methodology:
    - Config is stored in environment variables, not in code.
    - The .env file is a convenience for local development.
    - In production, env vars are set by the deployment system.
    - Secrets (API keys, passwords) are never hardcoded.

INTERACTIONS WITH OTHER MODULES:
    - runtime.py: Creates the AgentSettings instance and passes it everywhere.
    - orchestrator.py: Uses settings for approval timeouts, security limits.
    - sandbox.py: Uses domain allowlists/blocklists, download size limits.
    - browser.py: Uses browser profile paths and headless mode setting.
    - model_router.py: Uses API keys and model names.
    - Nearly every module: Uses path properties (runs_dir, logs_dir, etc.)

LEARNING NOTES:
    - pydantic-settings provides automatic .env file loading and type coercion.
    - `alias` maps environment variable names (UPPER_SNAKE_CASE) to Python
      attribute names (lower_snake_case) — a pydantic-settings convention.
    - Computed properties keep the directory structure DRY — changing
      `agent_home` automatically updates all derived paths.
=============================================================================
"""

from __future__ import annotations
# Postponed evaluation of annotations (PEP 563). Allows using modern
# type syntax like `str | None` and forward references without quotes.

import tempfile
import warnings
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
# pydantic-settings extends Pydantic's BaseModel to read configuration
# from environment variables, .env files, and other sources.
# BaseSettings automatically reads from env vars on instantiation.


class AgentSettings(BaseSettings):
    """
    Central configuration class for the entire agent system.

    HOW IT WORKS:
        1. On instantiation, pydantic-settings reads environment variables.
        2. If a `.env` file exists, it's loaded as a fallback.
        3. Fields with `alias` map to specific env var names.
        4. Type coercion happens automatically (e.g., "true" → bool).
        5. `extra="ignore"` means unknown env vars are silently skipped.

    DESIGN DECISION:
        All settings live in ONE class rather than scattered config files.
        This makes it easy to see the full configuration surface, generate
        documentation, and validate at startup (fail-fast on bad config).

    USAGE:
        settings = AgentSettings()  # reads from env/.env
        print(settings.openrouter_api_key)  # None if not set
        print(settings.runs_dir)  # .agent-home/runs
    """

    # model_config is a pydantic-settings directive that controls how
    # the class reads its configuration sources.
    model_config = SettingsConfigDict(
        env_file=".env",              # Load defaults from .env file
        env_file_encoding="utf-8",    # Explicit encoding for cross-platform
        extra="ignore",               # Don't fail on unknown env vars
    )

    # -------------------------------------------------------------------------
    # Core Paths
    # -------------------------------------------------------------------------
    # `agent_home` is the root directory for ALL runtime data: databases,
    # logs, downloads, browser profiles, metrics, etc. Everything is
    # contained under this single directory for easy cleanup and portability.
    #
    # WHY `.agent-home` (dot-prefixed)?
    #   Convention on Unix: dot-prefixed directories are hidden. This keeps
    #   the user's working directory clean. On Windows, it's just a name.
    agent_home: Path = Field(
        default_factory=lambda: Path.cwd() / ".agent-home",
        alias="AGENT_HOME",
    )

    # -------------------------------------------------------------------------
    # Model Provider Configuration
    # -------------------------------------------------------------------------
    # The agent supports TWO LLM providers with automatic failover:
    #   1. OpenRouter (primary) — a unified API for many models
    #   2. Google Gemini (fallback) — direct Gemini API
    #
    # WHY TWO PROVIDERS?
    #   Redundancy. If OpenRouter is down or rate-limited, the agent falls
    #   back to Gemini. Each provider also supports multiple API keys for
    #   further resilience (see model_router.py).
    openrouter_api_key: str | None = Field(default=None, alias="OPENROUTER_API_KEY")
    openrouter_model: str = Field(default="openrouter/auto", alias="OPENROUTER_MODEL")
    # "openrouter/auto" lets OpenRouter pick the best model for the task.
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        alias="OPENROUTER_BASE_URL",
    )
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.0-flash", alias="GEMINI_MODEL")
    # gemini-2.0-flash is Google's fast, cost-effective model — good for
    # an agent that makes many LLM calls per task.

    # -------------------------------------------------------------------------
    # Browser Configuration
    # -------------------------------------------------------------------------
    # The agent uses Playwright to automate a real Chromium browser.
    # These settings control how the browser is launched and configured.
    agent_browser_profile_source: Path | None = Field(
        default=None, alias="AGENT_BROWSER_PROFILE_SOURCE",
    )
    # Path to an existing Chrome user data directory. The agent will COPY
    # this profile (cookies, extensions, bookmarks) so it appears as a
    # real user — useful for sites that detect automation.
    agent_browser_profile_name: str | None = Field(
        default=None, alias="AGENT_BROWSER_PROFILE_NAME",
    )
    # Specific profile name within the Chrome user data directory
    # (e.g., "Default", "Profile 1").
    agent_browser_channel: str = Field(default="chrome", alias="AGENT_BROWSER_CHANNEL")
    # Which browser to use: "chrome" (system Chrome) or "chromium" (Playwright's bundled).
    agent_headless: bool = Field(default=False, alias="AGENT_HEADLESS")
    # Headless mode runs the browser without a visible window.
    # Default is False (visible) for debugging. Set True for CI/CD.

    # -------------------------------------------------------------------------
    # Daemon Configuration
    # -------------------------------------------------------------------------
    # The daemon is a background service that processes queued tasks.
    # These configure its network binding (not currently used for HTTP,
    # but reserved for future WebSocket/API expansion).
    daemon_host: str = Field(default="127.0.0.1", alias="AGENT_DAEMON_HOST")
    daemon_port: int = Field(default=8765, alias="AGENT_DAEMON_PORT")

    # -------------------------------------------------------------------------
    # Security Settings
    # -------------------------------------------------------------------------
    # These control the approval gate and sandbox restrictions.
    # They are the "safety knobs" that determine how much autonomy the agent has.
    auto_approve_low_risk: bool = Field(default=False, alias="AGENT_AUTO_APPROVE_LOW_RISK")
    # If True, LOW-risk actions (reading pages, extracting text) skip the
    # approval prompt. Useful for trusted environments.
    approval_timeout_seconds: float = Field(default=300.0, alias="AGENT_APPROVAL_TIMEOUT")
    # How long to wait for user approval before auto-rejecting. 5 minutes
    # is a reasonable default for interactive use.
    max_download_size_mb: int = Field(default=500, alias="AGENT_MAX_DOWNLOAD_SIZE_MB")
    # Prevents the agent from downloading excessively large files.
    max_run_duration_s: int = Field(default=600, alias="AGENT_MAX_RUN_DURATION")
    # Global timeout for an entire run (10 minutes). Prevents runaway loops.
    max_concurrent_browsers: int = Field(default=3, alias="AGENT_MAX_BROWSERS")
    # Limits concurrent browser instances to prevent resource exhaustion.
    max_prompt_length: int = Field(default=10_000, alias="AGENT_MAX_PROMPT_LENGTH")
    # Truncates user prompts to prevent abuse (e.g., injecting a novel as a prompt).
    allowed_domains: str = Field(default="", alias="AGENT_ALLOWED_DOMAINS")
    # Comma-separated list of allowed domains. Empty = all domains allowed.
    # When set, ONLY these domains can be accessed.
    blocked_domains: str = Field(default="", alias="AGENT_BLOCKED_DOMAINS")
    # Comma-separated list of blocked domains. Always includes localhost
    # and cloud metadata endpoints by default (see get_blocked_domains()).

    # -------------------------------------------------------------------------
    # Logging
    # -------------------------------------------------------------------------
    log_level: str = Field(default="INFO", alias="AGENT_LOG_LEVEL")
    # Standard Python log levels: DEBUG, INFO, WARNING, ERROR, CRITICAL.

    # -------------------------------------------------------------------------
    # Email (Optional)
    # -------------------------------------------------------------------------
    # SMTP configuration for the email_send tool. All optional — the
    # email tool checks for these before attempting to send.
    smtp_username: str | None = Field(default=None, alias="SMTP_USERNAME")
    smtp_password: str | None = Field(default=None, alias="SMTP_PASSWORD")
    smtp_from: str | None = Field(default=None, alias="SMTP_FROM")
    smtp_host: str = Field(default="smtp.gmail.com", alias="SMTP_HOST")
    smtp_port: int = Field(default=587, alias="SMTP_PORT")
    # Port 587 is the standard SMTP submission port (STARTTLS).
    # Port 465 is SMTPS (implicit TLS). Gmail uses 587.

    # -------------------------------------------------------------------------
    # Plugins
    # -------------------------------------------------------------------------
    plugin_dirs: str = Field(default="", alias="AGENT_PLUGIN_DIRS")
    # Comma-separated list of additional directories to scan for plugins.

    # =========================================================================
    # Computed Path Properties
    # =========================================================================
    # These properties derive all subdirectory paths from `agent_home`.
    # This is a DRY pattern: change `agent_home` and everything updates.
    #
    # WHY PROPERTIES (not just attributes)?
    #   Properties are computed on access, not stored. This means:
    #   1. No risk of stale values if agent_home changes.
    #   2. The Path objects are always fresh (no caching bugs).
    #   3. They serve as documentation of the directory structure.

    @property
    def profile_dir(self) -> Path:
        """User profile data (identity, preferences, professional info)."""
        return self.agent_home / "profile"

    @property
    def docs_dir(self) -> Path:
        """Indexed documents for the agent's knowledge base."""
        return self.agent_home / "docs"

    @property
    def runs_dir(self) -> Path:
        """Per-run directories containing artifacts, screenshots, logs."""
        return self.agent_home / "runs"

    @property
    def downloads_dir(self) -> Path:
        """Downloaded files (videos, documents, media)."""
        return self.agent_home / "downloads"

    @property
    def logs_dir(self) -> Path:
        """JSONL event logs, tool call logs, error logs."""
        return self.agent_home / "logs"

    @property
    def cache_dir(self) -> Path:
        """Browser profiles and other cached data."""
        return self.agent_home / "cache"

    @property
    def exports_dir(self) -> Path:
        """Exported datasets (CSV, JSON, Markdown)."""
        return self.agent_home / "exports"

    @property
    def queue_dir(self) -> Path:
        """JSON task files waiting to be processed by the daemon."""
        return self.agent_home / "queue"

    @property
    def daemon_dir(self) -> Path:
        """Daemon status file and heartbeat."""
        return self.agent_home / "daemon"

    @property
    def database_path(self) -> Path:
        """SQLite database for runs, artifacts, and approvals."""
        return self.agent_home / "agent.db"

    @property
    def browser_profile_dir(self) -> Path:
        """Cloned browser profile (copy of the user's Chrome profile)."""
        return self.cache_dir / "browser-profile"

    @property
    def metrics_dir(self) -> Path:
        """Per-run metrics JSON files and aggregate history."""
        return self.agent_home / "metrics"

    @property
    def audit_log_path(self) -> Path:
        """Immutable append-only audit log for security events."""
        return self.agent_home / "audit.jsonl"

    @property
    def plugins_dir(self) -> Path:
        """Local plugin directory (scanned in addition to pip entry points)."""
        return self.agent_home / "plugins"

    # =========================================================================
    # Domain Filtering Helpers
    # =========================================================================

    def get_allowed_domains(self) -> list[str]:
        """
        Parse the comma-separated allowed domains string into a list.

        Returns:
            Empty list if no restrictions (all domains allowed).
            Otherwise, a list of domain strings like ["example.com", "api.site.com"].

        SECURITY NOTE:
            An empty list means "allow all" — not "block all". This is
            intentional: by default, the agent can access any domain.
            Restricting domains is an opt-in security measure.
        """
        if not self.allowed_domains:
            return []
        return [d.strip() for d in self.allowed_domains.split(",") if d.strip()]

    def get_blocked_domains(self) -> list[str]:
        """
        Get the full list of blocked domains (defaults + user additions).

        The base blocklist always includes:
        - localhost, 127.0.0.1, 0.0.0.0 — prevent accessing local services
        - 169.254.169.254 — AWS/GCP/Azure cloud metadata endpoint
        - metadata.google.internal — GCP metadata endpoint

        WHY BLOCK CLOUD METADATA?
            Cloud metadata endpoints (169.254.169.254) expose credentials,
            tokens, and configuration. An agent tricked into fetching these
            could exfiltrate cloud credentials. This is a critical security
            measure for any cloud-deployed agent.

        Returns:
            A list of domain strings that the agent must never access.
        """
        base = ["localhost", "127.0.0.1", "0.0.0.0", "169.254.169.254", "metadata.google.internal"]
        if self.blocked_domains:
            base.extend(d.strip() for d in self.blocked_domains.split(",") if d.strip())
        return base

    def get_plugin_dirs(self) -> list[Path]:
        """
        Get all plugin directories (built-in + user-configured).

        Returns:
            A list of Path objects to scan for plugins. Always includes
            the built-in plugins_dir, plus any user-configured directories.
        """
        dirs = [self.plugins_dir]
        if self.plugin_dirs:
            dirs.extend(Path(d.strip()) for d in self.plugin_dirs.split(",") if d.strip())
        return dirs


# =========================================================================
# Directory Initialization
# =========================================================================

def _path_is_writable(path: Path) -> bool:
    """
    Return True when a directory can be created and written to.

    A simple mkdir() check is not enough on Windows when the directory
    already exists but inherited ACLs prevent file creation, so we also
    write and delete a tiny probe file.
    """
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def _fallback_agent_home() -> Path:
    """Fallback runtime home in the system temp directory."""
    return Path(tempfile.gettempdir()) / "local-agent"


def ensure_agent_home(settings: AgentSettings) -> None:
    """
    Create all required directories under agent_home if they don't exist.

    This is called once at startup (by runtime.py) to guarantee that all
    directories the system needs are present before any operation runs.

    WHY EXPLICIT INITIALIZATION?
        Rather than creating directories on-demand (which adds error handling
        to every file write), we create them all upfront. This:
        1. Fails fast if there's a permissions issue.
        2. Keeps file I/O code simple (no mkdir calls everywhere).
        3. Makes the directory structure visible on first run.

    Args:
        settings: The AgentSettings instance with all path configurations.

    LEARNING NOTE:
        `mkdir(parents=True, exist_ok=True)` is the idiomatic Python way to
        ensure a directory exists. `parents=True` creates intermediate
        directories (like `mkdir -p`), and `exist_ok=True` prevents errors
        if the directory already exists.
    """
    if not _path_is_writable(settings.agent_home):
        fallback = _fallback_agent_home()
        if not _path_is_writable(fallback):
            raise PermissionError(
                f"Configured AGENT_HOME '{settings.agent_home}' is not writable "
                f"and fallback '{fallback}' is also unavailable."
            )
        warnings.warn(
            f"AGENT_HOME '{settings.agent_home}' is not writable; using '{fallback}' instead.",
            RuntimeWarning,
            stacklevel=2,
        )
        settings.agent_home = fallback

    for directory in (
        settings.agent_home,
        settings.profile_dir,
        settings.docs_dir,
        settings.runs_dir,
        settings.downloads_dir,
        settings.logs_dir,
        settings.cache_dir,
        settings.exports_dir,
        settings.queue_dir,
        settings.daemon_dir,
        settings.metrics_dir,
        settings.plugins_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Single source of truth: all config in one class, loaded from env vars.
#   2. 12-Factor App pattern: config in environment, not in code.
#   3. pydantic-settings provides type coercion, validation, and .env loading.
#   4. Computed properties derive paths from a single root (DRY principle).
#   5. Security defaults: blocked metadata endpoints, size limits, timeouts.
#   6. The `alias` field maps env var names (SCREAMING_SNAKE) to Python
#      attributes (snake_case) — a pydantic-settings convention.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   runtime.py creates an AgentSettings instance and passes it to every
#   subsystem. This module is the "configuration backbone" — change a
#   value here (or in .env), and the entire system adapts.
#
# DESIGN PATTERNS TO NOTICE:
#   - Fail-fast: configuration is validated at import time by Pydantic.
#   - Separation of concerns: this module only handles config, not logic.
#   - Open/Closed: new settings are added as new fields, not by modifying
#     existing code.
# =============================================================================
