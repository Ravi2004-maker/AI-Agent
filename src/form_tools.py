"""
=============================================================================
form_tools.py — Form Automation Service with Synthetic Data Generation
=============================================================================

ROLE IN THE SYSTEM:
    This module automates web form filling and submission. It handles:
    1. Form field analysis (detect inputs, types, labels via JavaScript).
    2. Synthetic data generation (using Faker library).
    3. Profile-based data (use real user info from profile_memory).
    4. CSV-based data (bulk submissions from a CSV file).
    5. Field filling (type-specific: text, select, checkbox, radio, file).
    6. Form submission (find and click the submit button).
    7. Export (JSON and CSV of all submissions).

INTERACTIONS WITH OTHER MODULES:
    - orchestrator.py: Dispatches FORM_AUTOMATION tasks here.
    - browser.py: Uses BrowserManager for Playwright page control.
    - approval.py: Gates form submission behind user approval.
    - profile_memory.py: Loads user profile for PROFILE mode.
    - artifact_store.py: Registers screenshots and exports.

LEARNING NOTES:
    - Faker generates realistic fake data (names, emails, addresses).
    - CSS selector-based field targeting is more reliable than XPath.
    - The approval gate shows a preview screenshot before submission.
=============================================================================
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

from faker import Faker
from playwright.async_api import Page, TimeoutError as PlaywrightTimeoutError

from .approval import ApprovalGate
from .artifact_store import ArtifactStore
from .browser import BrowserManager
from .models import ArtifactKind, EventLevel, FormInputMode, RunContext, SubmissionRecord, TaskRequest
from .profile_memory import ProfileMemory
from .run_logger import RunLogger
from .utils import new_id, resolve_url, slugify, write_json


class SyntheticDataGenerator:
    """
    Generates realistic fake data for form fields using the Faker library.

    USAGE:
        generator = SyntheticDataGenerator()
        value = generator.value_for_field({"label": "Email Address", "type": "email"})
        # Returns something like "john.doe@example.com"

    FIELD MATCHING:
        The generator uses keyword matching on field labels and types:
        - "email" or type "email" → email address
        - "name" → full name
        - "phone" or type "tel" → phone number
        - "date" or type "date" → date string
        - textarea or "why"/"describe" → paragraph
        - checkbox → random boolean
        - select/radio → random option
        - Default → short sentence
    """

    def __init__(self) -> None:
        self.faker = Faker()

    def value_for_field(self, field: dict[str, Any], profile: dict[str, Any] | None = None) -> Any:
        """
        Generate an appropriate value for a form field.

        If a profile is provided, real user data is preferred over fake data.

        Args:
            field: Field metadata (label, type, name, options, etc.).
            profile: Optional user profile for real data.

        Returns:
            A value appropriate for the field type.
        """
        label = (field.get("label") or field.get("name") or "").lower()
        field_type = (field.get("type") or field.get("tag") or "text").lower()
        profile = profile or {}
        identity = profile.get("identity", {})

        # Match field label/type to appropriate Faker method.
        if "email" in label or field_type == "email":
            return identity.get("email") or self.faker.unique.email()
        if "name" in label:
            return identity.get("full_name") or self.faker.name()
        if "phone" in label or "mobile" in label or field_type == "tel":
            return identity.get("phone") or self.faker.phone_number()
        if "date" in label or field_type == "date":
            return str(self.faker.date_this_decade())
        if field_type in {"textarea"} or "why" in label or "describe" in label:
            return self.faker.paragraph(nb_sentences=3)
        if field_type == "checkbox":
            return bool(field.get("required") or random.choice([True, False]))
        options = field.get("options") or []
        if field_type in {"select", "radio"} and options:
            return random.choice(options)
        return self.faker.sentence(nb_words=6)


class FormAutomationService:
    """
    Automates web form filling and submission with approval gates.

    USAGE:
        service = FormAutomationService(browser_manager, artifact_store, logger, approval_gate, profile_memory)
        result = await service.submit_bulk(context, task)

    WORKFLOW:
        1. Launch browser and navigate to form URL.
        2. Analyze form fields (detect inputs, types, labels).
        3. Generate or load submission data.
        4. Show preview and request approval.
        5. Fill and submit form N times (task.count).
        6. Export submission records as JSON/CSV.
    """

    def __init__(
        self,
        browser_manager: BrowserManager,
        artifact_store: ArtifactStore,
        logger: RunLogger,
        approval_gate: ApprovalGate,
        profile_memory: ProfileMemory,
    ):
        self.browser_manager = browser_manager
        self.artifact_store = artifact_store
        self.logger = logger
        self.approval_gate = approval_gate
        self.profile_memory = profile_memory
        self.generator = SyntheticDataGenerator()

    async def analyze_fields(self, page: Page) -> list[dict[str, Any]]:
        """
        Analyze form fields on the page using JavaScript evaluation.

        This runs IN the browser to extract:
        - CSS selectors for each field (for reliable targeting).
        - Field type (text, email, select, checkbox, etc.).
        - Labels (from aria-label, <label>, placeholder, etc.).
        - Options (for select/radio fields).
        - Required status.

        WHY JAVASCRIPT?
            JavaScript has direct access to the DOM API, including:
            - element.labels (associated <label> elements)
            - aria-label and aria-labelledby (accessibility labels)
            - CSS.escape() (for safe CSS selector construction)
            These are hard to replicate with BeautifulSoup alone.

        Args:
            page: The Playwright page containing the form.

        Returns:
            List of dicts with selector, tag, type, name, label, required, options.
        """
        self.logger.tool_call("forms", "analyze_fields")
        fields = await page.evaluate(
            """
            () => {
              function cssPath(element) {
                if (element.id) return `#${CSS.escape(element.id)}`;
                const segments = [];
                let current = element;
                while (current && current.nodeType === Node.ELEMENT_NODE && current !== document.body) {
                  let selector = current.tagName.toLowerCase();
                  if (current.getAttribute('name')) {
                    selector += `[name="${current.getAttribute('name')}"]`;
                    segments.unshift(selector);
                    break;
                  }
                  const siblings = Array.from(current.parentElement ? current.parentElement.children : []);
                  const index = siblings.indexOf(current) + 1;
                  selector += `:nth-child(${index})`;
                  segments.unshift(selector);
                  current = current.parentElement;
                }
                return segments.join(' > ');
              }

              function labelFor(element) {
                const aria = element.getAttribute('aria-label');
                if (aria) return aria;
                const labelledBy = element.getAttribute('aria-labelledby');
                if (labelledBy) {
                  const target = document.getElementById(labelledBy);
                  if (target) return target.innerText.trim();
                }
                if (element.labels && element.labels.length > 0) {
                  return Array.from(element.labels).map((item) => item.innerText.trim()).join(' ');
                }
                const closestLabel = element.closest('label');
                if (closestLabel) return closestLabel.innerText.trim();
                const container = element.closest('[role="listitem"], .freebirdFormviewerViewItemsItemItem, div');
                if (container) {
                  const heading = container.querySelector('label, legend, [role="heading"], .freebirdFormviewerComponentsQuestionBaseTitle');
                  if (heading) return heading.innerText.trim();
                }
                return element.getAttribute('placeholder') || element.getAttribute('name') || '';
              }

              const nodes = Array.from(document.querySelectorAll('input, textarea, select'));
              return nodes
                .filter((node) => node.offsetParent !== null)
                .map((node) => {
                  const tag = node.tagName.toLowerCase();
                  const type = (node.getAttribute('type') || tag).toLowerCase();
                  const options = tag === 'select'
                    ? Array.from(node.querySelectorAll('option'))
                        .map((option) => option.value || option.innerText.trim())
                        .filter(Boolean)
                    : [];
                  return {
                    selector: cssPath(node),
                    tag,
                    type,
                    name: node.getAttribute('name') || '',
                    label: labelFor(node),
                    required: node.required || node.getAttribute('aria-required') === 'true',
                    options,
                  };
                });
            }
            """
        )
        return fields

    def build_payloads(
        self,
        fields: list[dict[str, Any]],
        count: int,
        mode: FormInputMode,
        csv_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        """
        Build submission payloads based on the input mode.

        Args:
            fields: Analyzed field metadata.
            count: Number of submissions to generate.
            mode: SYNTHETIC (Faker), PROFILE (user data), or CSV.
            csv_path: Path to CSV file (for CSV mode).

        Returns:
            List of payload dicts (selector → value).
        """
        profile = self.profile_memory.load_profile() if mode == FormInputMode.PROFILE else {}
        if mode == FormInputMode.CSV and csv_path:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                return list(csv.DictReader(handle))
        payloads: list[dict[str, Any]] = []
        for _ in range(count):
            payload = {}
            for field in fields:
                payload[field["selector"]] = self.generator.value_for_field(field, profile=profile)
            payloads.append(payload)
        return payloads

    async def fill_field(self, page: Page, field: dict[str, Any], value: Any) -> None:
        """
        Fill a single form field with a value.

        Uses Playwright locators for reliable element targeting.
        Handles different field types with appropriate interactions.

        Args:
            page: The Playwright page.
            field: Field metadata (selector, type, etc.).
            value: The value to fill.
        """
        selector = field["selector"]
        field_type = field["type"]
        locator = page.locator(selector).first
        if field_type in {"text", "email", "date", "tel", "search", "url", "password", "number"}:
            await locator.fill(str(value))
        elif field_type == "textarea":
            await locator.fill(str(value))
        elif field_type == "select":
            await locator.select_option(str(value))
        elif field_type == "checkbox":
            if bool(value):
                await locator.check()
            else:
                await locator.uncheck()
        elif field_type == "radio":
            await locator.check()
        elif field_type == "file":
            # For file uploads, use the first file from the docs directory.
            candidate = next(self.profile_memory.settings.docs_dir.rglob("*"), None)
            if candidate:
                await locator.set_input_files(str(candidate))
            else:
                self.logger.event(
                    "forms.file_upload_skipped",
                    "No local file was available for upload field.",
                    level=EventLevel.WARNING,
                    selector=selector,
                )
        else:
            await locator.fill(str(value))

    async def submit_bulk(self, context: RunContext, task: TaskRequest) -> dict[str, Any]:
        """
        Execute bulk form submissions with approval gate.

        FULL WORKFLOW:
            1. Launch browser and navigate to form URL.
            2. Analyze form fields.
            3. Generate/load submission data.
            4. Save field analysis and preview as artifacts.
            5. Take screenshot and request approval.
            6. Fill and submit the form N times.
            7. Export submissions as JSON and CSV.

        Args:
            context: The run context.
            task: The task request.

        Returns:
            Dict with submitted count, json_path, and csv_path.
        """
        submissions: list[SubmissionRecord] = []
        async with self.browser_manager.launch() as browser_context:
            page = await self.browser_manager.new_page(browser_context, task.url)
            fields = await self.analyze_fields(page)
            payloads = self.build_payloads(
                fields=fields,
                count=task.count,
                mode=task.mode,
                csv_path=Path(task.metadata["csv_path"]) if task.metadata.get("csv_path") else None,
            )
            # Save field analysis as an artifact.
            field_snapshot_path = Path(context.exports_dir) / "detected_fields.json"
            write_json(field_snapshot_path, {"fields": fields})
            self.artifact_store.register(context, ArtifactKind.EXPORT, field_snapshot_path, purpose="field_analysis")

            # Take a preview screenshot and request approval.
            preview = payloads[0] if payloads else {}
            preview_path = Path(context.exports_dir) / "preview_submission.json"
            write_json(preview_path, preview)
            screenshot_path = Path(context.screenshots_dir) / "approval-preview.png"
            await page.screenshot(path=str(screenshot_path), full_page=True)
            self.artifact_store.register(context, ArtifactKind.SCREENSHOT, screenshot_path, purpose="approval_preview")
            self.approval_gate.request(
                context,
                step="submit_form",
                action_summary=f"Submit {task.count} form response(s).",
                target=task.url,
                evidence={
                    "preview_path": str(preview_path),
                    "screenshot_path": str(screenshot_path),
                    "field_count": len(fields),
                },
            )

            # Fill and submit the form for each payload.
            for index, payload in enumerate(payloads, start=1):
                if index > 1:
                    await page.goto(task.url, wait_until="domcontentloaded")
                self.logger.event("forms.fill_start", f"Filling response {index} of {len(payloads)}.", response_index=index)
                for field in fields:
                    value = payload.get(field["selector"])
                    try:
                        await self.fill_field(page, field, value)
                    except Exception as exc:
                        self.logger.event(
                            "forms.fill_error",
                            "Field fill failed.",
                            level=EventLevel.WARNING,
                            selector=field["selector"],
                            label=field.get("label"),
                            error=str(exc),
                        )
                await self._submit_page(page)
                record = SubmissionRecord(
                    record_id=new_id("submission"),
                    values=payload,
                    success=True,
                    response_url=page.url,
                    message="Submitted successfully.",
                )
                submissions.append(record)
                response_shot = Path(context.screenshots_dir) / f"submission-{index}.png"
                await page.screenshot(path=str(response_shot), full_page=True)
                self.artifact_store.register(context, ArtifactKind.SCREENSHOT, response_shot, submission_index=index)

        # Export submissions as JSON and CSV.
        export_root = Path(task.output_dir) if task.output_dir else Path(context.exports_dir)
        export_root.mkdir(parents=True, exist_ok=True)
        json_path = export_root / "submissions.json"
        write_json(json_path, {"submissions": [record.model_dump(mode="json") for record in submissions]})
        self.artifact_store.register(context, ArtifactKind.EXPORT, json_path, purpose="submissions_json")
        csv_path = export_root / "submissions.csv"
        self._write_submission_csv(csv_path, submissions)
        self.artifact_store.register(context, ArtifactKind.EXPORT, csv_path, purpose="submissions_csv")
        return {"submitted": len(submissions), "json_path": str(json_path), "csv_path": str(csv_path)}

    async def _submit_page(self, page: Page) -> None:
        """
        Find and click the submit button on the page.

        Tries multiple selectors in order of preference:
        1. button[type="submit"]
        2. input[type="submit"]
        3. div[role="button"]
        4. text=Submit
        5. text=Send
        """
        self.logger.tool_call("forms", "submit_page")
        candidates = [
            'button[type="submit"]',
            'input[type="submit"]',
            'div[role="button"]',
            'text=Submit',
            'text=Send',
        ]
        for selector in candidates:
            try:
                locator = page.locator(selector).first
                if await locator.count() > 0:
                    await locator.click()
                    await page.wait_for_load_state("networkidle", timeout=5_000)
                    return
            except PlaywrightTimeoutError:
                return
            except Exception:
                continue
        raise RuntimeError("Could not find a submit control on the page.")

    def _write_submission_csv(self, path: Path, submissions: list[SubmissionRecord]) -> None:
        """Write submission records to a CSV file."""
        fieldnames = sorted({key for submission in submissions for key in submission.values})
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames + ["record_id", "submitted_at", "success", "response_url"])
            writer.writeheader()
            for submission in submissions:
                row = dict(submission.values)
                row.update(
                    {
                        "record_id": submission.record_id,
                        "submitted_at": submission.submitted_at.isoformat(),
                        "success": submission.success,
                        "response_url": submission.response_url,
                    }
                )
                writer.writerow(row)


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Form automation requires reliable field detection (JavaScript-based).
#   2. Three data modes: synthetic (Faker), profile (real data), CSV (bulk).
#   3. The approval gate shows a preview before any submission.
#   4. CSS selectors are more reliable than XPath for field targeting.
#   5. Multiple submit button selectors handle different form designs.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   orchestrator._run_form() → FormAutomationService.submit_bulk()
#   The service uses BrowserManager for page control, ApprovalGate for
#   safety, and ArtifactStore for persisting results.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add CAPTCHA detection and handling.
#   - Add form validation error recovery.
#   - Support multi-page forms (wizard-style).
#   - Add field-level retry on fill errors.
# =============================================================================
