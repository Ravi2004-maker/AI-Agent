"""
=============================================================================
data_tool.py â€” Data Transformation and Analysis Tools
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 5 data tools:

    1. data_parse_csv: Parse CSV files into list of dicts.
    2. data_parse_json: Parse JSON files.
    3. data_write_csv: Write records to CSV files.
    4. data_filter: Filter records by field value.
    5. data_aggregate: Compute statistics on numeric fields.

    These tools enable the LLM to work with structured data â€” reading,
    filtering, transforming, and writing CSV/JSON files.

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers each function.
    - csv: Python's built-in CSV reader/writer.
    - json: Python's built-in JSON parser.
    - agentic_loop.py: LLM selects these tools for data processing.

LEARNING NOTES:
    - csv.DictReader: Reads CSV rows as dicts (header row = keys).
    - csv.DictWriter: Writes dicts as CSV rows (keys = header row).
    - zip(range(limit), reader): Limits iteration to first N rows.
    - json.loads(): Parses JSON string â†’ Python object.
    - json.dumps(): Serializes Python object â†’ JSON string.
=============================================================================
"""



from __future__ import annotations

import csv
import json
from io import StringIO
from pathlib import Path
from typing import Any

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="data_parse_csv",
    description="Parse a CSV file and return records as a list of dicts.",
    parameters=[
        ToolParameter(name="path", description="Path to CSV file.", type="string"),
        ToolParameter(name="limit", description="Max rows to return.", type="integer", required=False, default="100"),
    ],
    risk_level=RiskLevel.LOW,
    category="data",
)
async def data_parse_csv(path: str, limit: int = 100, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Parse a CSV file into a list of dicts.

    LEARNING NOTE:
        csv.DictReader uses the first row as headers (keys for each dict).
        zip(range(limit), reader) limits the iteration to 'limit' rows
        without reading the entire file into memory.
    """
    p = Path(path)
    if not p.exists():
        return {"success": False, "error": f"File not found: {path}"}
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [row for _, row in zip(range(limit), reader)]
    return {"success": True, "rows": rows, "count": len(rows), "columns": list(rows[0].keys()) if rows else []}


@register_tool(
    name="data_parse_json",
    description="Parse a JSON file and return its content.",
    parameters=[
        ToolParameter(name="path", description="Path to JSON file.", type="string"),
    ],
    risk_level=RiskLevel.LOW,
    category="data",
)
async def data_parse_json(path: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Parse a JSON file and return its content.

    SMART TRUNCATION:
        If the JSON is small (< 5000 chars), return the full object.
        If large, return the pretty-printed string (truncated to 5000 chars).
        This lets the LLM work with small datasets directly while
        getting a preview of large ones.
    """
    p = Path(path)
    if not p.exists():
        return {"success": False, "error": f"File not found: {path}"}
    data = json.loads(p.read_text(encoding="utf-8"))
    preview = json.dumps(data, indent=2)[:5000]
    return {"success": True, "data": data if len(json.dumps(data)) < 5000 else preview, "type": type(data).__name__}


@register_tool(
    name="data_write_csv",
    description="Write records (list of dicts) to a CSV file.",
    parameters=[
        ToolParameter(name="path", description="Target CSV path.", type="string"),
        ToolParameter(name="records_json", description="JSON string of list of dicts.", type="string"),
    ],
    risk_level=RiskLevel.MEDIUM,
    requires_approval=True,
    category="data",
)
async def data_write_csv(path: str, records_json: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Write a list of dicts to a CSV file.

    LEARNING NOTE:
        records_json is a JSON string (not a Python list) because tool
        parameters are always strings. json.loads() converts it to a list.
        csv.DictWriter uses the first record's keys as column headers.
    """
    try:
        records = json.loads(records_json)
    except json.JSONDecodeError as exc:
        return {"success": False, "error": f"Invalid JSON: {exc}"}
    if not records:
        return {"success": False, "error": "No records provided."}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Use first record's keys as column headers.
    fieldnames = list(records[0].keys())
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return {"success": True, "path": str(p), "rows_written": len(records)}


@register_tool(
    name="data_filter",
    description="Filter records by a field value. Returns matching records.",
    parameters=[
        ToolParameter(name="records_json", description="JSON string of list of dicts.", type="string"),
        ToolParameter(name="field", description="Field name to filter on.", type="string"),
        ToolParameter(name="value", description="Value to match (substring, case-insensitive).", type="string"),
    ],
    risk_level=RiskLevel.LOW,
    category="data",
)
async def data_filter(records_json: str, field: str, value: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Filter records where a field contains the given value (substring, case-insensitive).

    LEARNING NOTE:
        str(r.get(field, "")).lower() handles missing fields gracefully
        (returns empty string) and converts to lowercase for case-insensitive
        matching. The 'in' operator checks for substring containment.
    """
    try:
        records = json.loads(records_json)
    except json.JSONDecodeError as exc:
        return {"success": False, "error": f"Invalid JSON: {exc}"}
    matches = [r for r in records if value.lower() in str(r.get(field, "")).lower()]
    return {"success": True, "matches": matches, "count": len(matches)}


@register_tool(
    name="data_aggregate",
    description="Compute basic statistics on a numeric field.",
    parameters=[
        ToolParameter(name="records_json", description="JSON string of list of dicts.", type="string"),
        ToolParameter(name="field", description="Numeric field name.", type="string"),
    ],
    risk_level=RiskLevel.LOW,
    category="data",
)
async def data_aggregate(records_json: str, field: str, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Compute basic statistics (count, sum, mean, min, max) on a numeric field.

    LEARNING NOTE:
        float(r.get(field, 0)) tries to convert the field value to a number.
        If conversion fails (TypeError, ValueError), the record is skipped.
        This handles mixed data gracefully (e.g., some rows have numbers,
        others have text).
    """
    try:
        records = json.loads(records_json)
    except json.JSONDecodeError as exc:
        return {"success": False, "error": f"Invalid JSON: {exc}"}
    values = []
    for r in records:
        try:
            values.append(float(r.get(field, 0)))
        except (TypeError, ValueError):
            continue
    if not values:
        return {"success": False, "error": f"No numeric values found for field '{field}'."}
    return {
        "success": True,
        "field": field,
        "count": len(values),
        "sum": sum(values),
        "mean": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
    }


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Five data tools: parse_csv, parse_json, write_csv, filter, aggregate.
#   2. csv.DictReader/DictWriter for CSV â†” dict conversion.
#   3. Smart truncation: full data for small datasets, preview for large.
#   4. Case-insensitive substring matching for filtering.
#   5. Graceful handling of non-numeric values in aggregation.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   agentic_loop â†’ LLM selects "data_parse_csv" â†’ reads data â†’
#   LLM selects "data_filter" â†’ filters records â†’
#   LLM selects "data_write_csv" â†’ approval â†’ writes output.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add data_sort (sort by field).
#   - Add data_merge (join two datasets).
#   - Add data_transform (rename/add/remove columns).
#   - Add Excel (.xlsx) support via openpyxl.
# =============================================================================

