"""
=============================================================================
__init__.py — Package Entry Point
=============================================================================

ROLE IN THE SYSTEM:
    This file marks the 'agent' directory as a Python package and exports
    the CLI application. When users run 'python -m agent' or import the
    package, this file is executed first.

INTERACTIONS WITH OTHER MODULES:
    - cli.py: Imports and re-exports the Typer CLI application.

LEARNING NOTES:
    - __all__: Defines the public API of the package. When someone does
      'from agent import *', only 'app' is imported.
    - __init__.py: Python requires this file to treat a directory as a
      package. It can be empty, but often exports key symbols.
=============================================================================
"""

"""Local autonomous agent package."""

from .cli import app

__all__ = ["app"]
