# Agent Core

This package forms the foundational logic and orchestration for the AI agent. It manages configuration, browser lifecycle, and the main execution flow.

## Components

- `config.py`: Defines the `AgentConfig` class. It is responsible for parsing configuration from environment variables or explicitly provided values. It handles defaults for timeouts, headless mode, and viewport settings.
- `browser.py`: Defines the `BrowserManager` class. It encapsulates the Playwright API, handling the starting, closing, and fundamental navigation (`goto`) of the browser session. It creates the `Browser`, `BrowserContext`, and `Page` objects.
- `core.py`: Defines the main `Agent` class. It orchestrates the configuration and the browser manager. The `run` method demonstrates a basic flow: starting the browser, navigating to a URL, and extracting the page title.

## Contributing

Modifications to this package should be handled carefully as they affect the entire agent runtime.
- Ensure changes in configuration are reflected in `config.py` and the root `README.md`.
- Keep the `BrowserManager` focused on fundamental browser operations. Higher-level interactions should be placed in `src/actions/`.
