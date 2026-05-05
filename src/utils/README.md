# Utils

This package contains generic utility functions and helpers used across the AI agent project.

## Current Utilities

- `logger.py`: Provides the `setup_logger` function for consistent, standardized logging throughout the application. It uses Python's built-in `logging` module.

## Contributing

When adding new utilities:
- Create a new file for distinct functionalities (e.g., `strings.py`, `time_helpers.py`).
- Utilities should not depend on core agent logic (`src/agent/`) to prevent circular dependencies.
- Include docstrings explaining the purpose and usage of the utility.
- Add tests in the `tests/` directory to verify functionality.
