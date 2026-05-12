"""
=============================================================================
plugin_manager.py — Plugin Discovery, Loading, and Management
=============================================================================

ROLE IN THE SYSTEM:
    This module discovers and loads plugins from two sources:
    1. Entry Points: pip-installed packages that declare 'agent.plugins'
       in their setup.py/pyproject.toml.
    2. Plugin Directories: Python files in configured plugin dirs.

    Each plugin module must expose a ``register(hooks, registry)`` function
    that registers lifecycle hooks and/or tools.

    PLUGIN CONTRACT:
        A plugin is a Python module that exposes:
        - register(hooks, registry) — called on load to register hooks/tools
        - __version__ (optional) — version string
        - __description__ (optional) — human-readable description

INTERACTIONS WITH OTHER MODULES:
    - config.py: AgentSettings provides plugin directory paths.
    - hooks.py: HookRegistry for registering lifecycle hooks.
    - tools/__init__.py: ToolRegistry for registering new tools.
    - cli.py: 'plugins' command lists and manages plugins.

LEARNING NOTES:
    - Entry Points: A Python packaging mechanism for discoverable plugins.
      Packages declare entry points in their metadata, and consumers
      (like this manager) can discover them without knowing the package name.
    - importlib.util.spec_from_file_location(): Loads a Python module
      from an arbitrary file path (not just from sys.path).
    - @dataclass: Auto-generates __init__, __repr__, __eq__ from field
      definitions. A modern alternative to writing boilerplate classes.
=============================================================================
"""

from __future__ import annotations

import importlib
import importlib.metadata
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import AgentSettings
from .hooks import HookRegistry, hooks
from .logging_config import get_logger
from .tools import ToolRegistry, registry as tool_registry

logger = get_logger("plugins")


@dataclass
class PluginInfo:
    """
    Metadata about a loaded (or discovered) plugin.

    LEARNING NOTE:
        @dataclass auto-generates __init__ from these field declarations.
        Fields with default values must come after fields without defaults.
        'field' is not used here — simple defaults work directly.
    """
    name: str
    version: str = "0.0.0"
    description: str = ""
    # Source where the plugin was discovered: "entrypoint" or "directory".
    source: str = ""
    # The module name (for importlib) or file path (for directory plugins).
    module_name: str = ""
    enabled: bool = True
    # Error message if loading failed (None if successful).
    error: str | None = None


class PluginManager:
    """
    Discover, load, and manage plugins from entry points and directories.

    USAGE:
        manager = PluginManager(settings)
        summary = manager.load_all()  # Discover + load all plugins
        plugins = manager.list_plugins()  # List loaded plugins
    """

    def __init__(
        self,
        settings: AgentSettings,
        hook_registry: HookRegistry | None = None,
        tool_reg: ToolRegistry | None = None,
    ) -> None:
        self.settings = settings
        # Default to the global hook and tool registries if not provided.
        self.hooks = hook_registry or hooks
        self.tools = tool_reg or tool_registry
        # Internal registry of loaded plugins (name → PluginInfo).
        self._plugins: dict[str, PluginInfo] = {}

    def discover_all(self) -> list[PluginInfo]:
        """
        Discover plugins from all sources (entry points + directories).

        Returns:
            List of PluginInfo objects (not yet loaded — just discovered).
        """
        discovered: list[PluginInfo] = []
        discovered.extend(self._discover_entrypoints())
        discovered.extend(self._discover_directories())
        return discovered

    def _discover_entrypoints(self) -> list[PluginInfo]:
        """
        Discover plugins via pip entry points.

        ENTRY POINTS EXPLAINED:
            When a package is pip-installed, it can declare entry points
            in its metadata. The 'agent.plugins' group is our convention.
            Example pyproject.toml:

                [project.entry-points."agent.plugins"]
                my_plugin = "my_package.plugin"

            This lets users install plugins with 'pip install my-plugin'
            and have them automatically discovered.

        COMPATIBILITY:
            importlib.metadata.entry_points() returns different types
            in different Python versions. The code handles both:
            - Python 3.9: returns a dict
            - Python 3.10+: returns a SelectableGroups (with .select())
        """
        found: list[PluginInfo] = []
        try:
            eps = importlib.metadata.entry_points()
            # Handle both Python 3.9 (dict) and 3.10+ (SelectableGroups) APIs.
            group = eps.get("agent.plugins", []) if isinstance(eps, dict) else eps.select(group="agent.plugins")
            for ep in group:
                info = PluginInfo(
                    name=ep.name,
                    source="entrypoint",
                    module_name=ep.value if hasattr(ep, "value") else str(ep),
                )
                found.append(info)
        except Exception as exc:
            logger.warning("Failed to scan entry points: %s", exc)
        return found

    def _discover_directories(self) -> list[PluginInfo]:
        """
        Discover plugins from configured plugin directories.

        DISCOVERY RULES:
            - .py files (not starting with _): treated as single-file plugins.
            - Directories with __init__.py: treated as package plugins.
            - Files starting with _ are skipped (convention for private modules).
        """
        found: list[PluginInfo] = []
        for plugin_dir in self.settings.get_plugin_dirs():
            if not plugin_dir.exists():
                continue
            for item in plugin_dir.iterdir():
                if item.suffix == ".py" and not item.name.startswith("_"):
                    # Single-file plugin: my_plugin.py
                    info = PluginInfo(
                        name=item.stem,
                        source="directory",
                        module_name=str(item),
                    )
                    found.append(info)
                elif item.is_dir() and (item / "__init__.py").exists():
                    # Package plugin: my_plugin/__init__.py
                    info = PluginInfo(
                        name=item.name,
                        source="directory",
                        module_name=str(item / "__init__.py"),
                    )
                    found.append(info)
        return found

    def load_plugin(self, info: PluginInfo) -> bool:
        """
        Load and register a single plugin.

        LOADING STRATEGY:
            - Entry point plugins: importlib.import_module() (standard import).
            - Directory plugins: spec_from_file_location() (load from arbitrary path).

        PLUGIN CONTRACT:
            After loading, if the module has a 'register' function,
            it's called with (hooks, tools) so the plugin can register
            its hooks and tools.

        Returns:
            True if the plugin loaded successfully, False otherwise.
        """
        try:
            if info.source == "entrypoint":
                # Standard import — module must be on sys.path.
                module = importlib.import_module(info.module_name)
            elif info.source == "directory":
                # Load from file path — works for modules outside sys.path.
                spec_path = Path(info.module_name)
                spec = importlib.util.spec_from_file_location(info.name, str(spec_path))
                if not spec or not spec.loader:
                    info.error = f"Could not create module spec from {spec_path}"
                    info.enabled = False
                    return False
                module = importlib.util.module_from_spec(spec)
                # Register in sys.modules so relative imports work within the plugin.
                sys.modules[info.name] = module
                spec.loader.exec_module(module)
            else:
                info.error = f"Unknown source: {info.source}"
                info.enabled = False
                return False

            # Call the plugin's register function if it exists.
            register_fn = getattr(module, "register", None)
            if register_fn:
                register_fn(self.hooks, self.tools)

            # Read optional metadata from the module.
            info.version = getattr(module, "__version__", "0.0.0")
            info.description = getattr(module, "__description__", "")
            info.enabled = True
            self._plugins[info.name] = info
            logger.info("Loaded plugin: %s v%s from %s", info.name, info.version, info.source)
            return True

        except Exception as exc:
            # Plugin failed to load — record the error but don't crash.
            info.error = str(exc)
            info.enabled = False
            self._plugins[info.name] = info
            logger.error("Failed to load plugin %s: %s", info.name, exc)
            return False

    def load_all(self) -> dict[str, Any]:
        """
        Discover and load all plugins. Returns a summary.

        Returns:
            Dict with discovered/loaded/failed counts and plugin details.
        """
        discovered = self.discover_all()
        loaded = 0
        failed = 0
        for info in discovered:
            if self.load_plugin(info):
                loaded += 1
            else:
                failed += 1
        return {
            "discovered": len(discovered),
            "loaded": loaded,
            "failed": failed,
            "plugins": {name: {"version": p.version, "source": p.source, "enabled": p.enabled, "error": p.error}
                        for name, p in self._plugins.items()},
        }

    def get_plugin(self, name: str) -> PluginInfo | None:
        """Get a loaded plugin by name."""
        return self._plugins.get(name)

    def list_plugins(self) -> list[dict[str, Any]]:
        """List all loaded plugins with their metadata."""
        return [
            {
                "name": p.name,
                "version": p.version,
                "source": p.source,
                "enabled": p.enabled,
                "description": p.description,
                "error": p.error,
            }
            for p in self._plugins.values()
        ]

    def unload_plugin(self, name: str) -> bool:
        """
        Unload a plugin by removing its hooks and re-registering remaining plugins.

        WHY RE-REGISTER?
            When a plugin registers hooks, there's no way to "unregister" just
            that plugin's hooks (hooks don't track which plugin registered them).
            So we clear all hooks and re-register from the remaining plugins.

        LEARNING NOTE:
            This is a limitation of the current hook system. A more sophisticated
            approach would tag each hook with its source plugin for selective removal.
        """
        plugin = self._plugins.pop(name, None)
        if not plugin:
            return False
        # Clear all hooks and re-register from remaining plugins.
        self.hooks.clear()
        remaining = {n: p for n, p in self._plugins.items() if p.enabled}
        for info in remaining.values():
            self.load_plugin(info)
        logger.info("Unloaded plugin: %s", name)
        return True


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Two discovery sources: pip entry points and plugin directories.
#   2. Entry points enable 'pip install' → automatic discovery.
#   3. spec_from_file_location() loads modules from arbitrary file paths.
#   4. Plugin contract: register(hooks, registry) function.
#   5. Failed plugins are recorded with error messages, not silently dropped.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   PluginManager is initialized during startup. Plugins can register
#   new tools (via ToolRegistry) and lifecycle hooks (via HookRegistry),
#   extending the agent's capabilities without modifying core code.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add plugin dependencies (one plugin requires another).
#   - Add plugin version compatibility checks.
#   - Add hot-reload (reload plugin without restarting daemon).
#   - Tag hooks with their source plugin for selective unloading.
#   - Add plugin sandboxing (restrict what plugins can access).
# =============================================================================
