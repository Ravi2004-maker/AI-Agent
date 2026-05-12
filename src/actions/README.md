# Actions

This package contains specific actions that the AI agent can perform using the Playwright browser session.

Currently, this package is designed to house functions or classes that implement discrete, reusable browser interactions (e.g., clicking buttons, filling forms, extracting specific data).

## Contributing

When adding new actions:
- Create a new module (e.g., `navigation.py`, `forms.py`) or add to an existing one.
- Ensure your functions or classes take necessary Playwright objects (like `Page` or `Locator`) or the `BrowserManager` as arguments.
- Add corresponding tests in the `tests/` directory.
- Keep actions focused and modular.
