from __future__ import annotations

from typing import Any


EXTRACTION_PROMPT = """Perform lossless structured transcription of every laboratory result
visible in this report image.

Rules:
- Read only the image. Never assume, calculate, correct, translate, or clinically interpret text.
- Return one result object per measured or qualitative laboratory result.
- raw_row_text is mandatory evidence. Copy every visible cell belonging to the result from left
  to right, preserving spelling, capitalization, punctuation, decimal separators, inequality
  signs, arrows, asterisks, and words. Join cells with ` | ` only as a serialization delimiter.
- Never HTML-escape symbols: emit the visible Unicode character such as >=, <=, ↑, or ↓.
- Keep raw_name, raw_value_text, raw_unit, reference_text, panel_name, and sample_type exactly as
  printed. Do not silently fix spelling or normalize units.
- normalized_unit is a second, machine-friendly spelling of raw_unit. Standardize only notation,
  never the numeric value or scale. Use forms such as g/L, mg/dL, mmol/L, umol/L, U/L, mIU/L,
  10^9/L, 10^12/L, %, fL, pg, and mm/h. For count concentrations omit words such as cells or
  кл: `10^9 кл/л` becomes `10^9/L`. Use null when raw_unit is absent or uncertain.
- raw_name is the complete printed test-name cell. If a method is printed inside that cell, keep
  it in raw_name and also copy it to method.
- raw_value_text is the complete printed result cell, including qualifiers, signs, flags, and
  words. If a unit is printed inside the same cell, keep it there and also copy it to raw_unit.
- raw_value is numeric only when one unambiguous number is present; otherwise use null.
- value_modifier contains <, <=, >, >=, or ~ only when printed; otherwise use null.
- Fill reference_low/reference_high only for one unambiguous simple numeric interval. Preserve
  the complete printed criterion in reference_text even when numeric bounds are also filled.
- abnormal_flag contains only an explicitly printed flag or symbol such as H, L, #, *, ↑, or ↓.
  Never infer abnormality by comparing the value with the reference interval.
- method and comment contain only explicitly printed result-specific text; otherwise use null.
- sample_type must be null unless the specimen is explicitly stated.
- Keep columns horizontally aligned: never pair a test with the value, unit, or reference
  range from an adjacent row. Re-read each row horizontally before returning it.
- Section headings such as CBC, DLC, or Biochemistry are panels, not measured results. Use the
  most specific printed panel/profile heading for following rows; use a department heading only
  when no nested panel exists. Assign panel headings to rows instead of putting them in
  unparsed_result_lines.
- Copy any visible result-like line that cannot be assigned confidently to a row into
  unparsed_result_lines instead of discarding or guessing it.
- report_date must be copied only from text explicitly attached to a Report Date or Reporting
  Date label. Never substitute collection, billing, registration, or sample dates.
- Copy every explicitly printed analyzer, instrument, equipment name, and model number into
  document_equipment. Preserve the visible text and never infer a device that is not printed.
- Copy every explicitly printed document-level measurement method into document_method_context.
  Equipment and method lines may appear below or beside the result table. Never discard them as
  prose and never infer a method only from an equipment name.
- Exclude billing items, patient demographics, diagnoses, medications, addresses, and prose.
- Never return patient names, IDs, phone numbers, addresses, or other identifying data.
- Use null for absent fields and an empty results list if no lab results are visible.
"""


NULLABLE_STRING: dict[str, Any] = {"type": ["string", "null"]}
NULLABLE_NUMBER: dict[str, Any] = {"type": ["number", "null"]}


RESULT_PROPERTIES: dict[str, Any] = {
    "panel_name": {
        "type": ["string", "null"],
        "description": "Nearest printed section or panel heading.",
    },
    "raw_row_text": {
        "type": "string",
        "description": "All visible cells for this result, copied verbatim left to right.",
    },
    "raw_name": {"type": "string", "description": "Test name exactly as printed."},
    "raw_value_text": {
        "type": "string",
        "description": "Complete value exactly as printed, including qualitative values.",
    },
    "raw_value": NULLABLE_NUMBER,
    "value_modifier": {
        "type": ["string", "null"],
        "enum": [None, "<", "<=", ">", ">=", "~"],
    },
    "raw_unit": {
        "type": ["string", "null"],
        "description": "Unit exactly as printed; null when absent.",
    },
    "normalized_unit": {
        "type": ["string", "null"],
        "description": "Canonical unit notation without changing value or scale.",
    },
    "reference_low": NULLABLE_NUMBER,
    "reference_high": NULLABLE_NUMBER,
    "reference_text": {
        "type": ["string", "null"],
        "description": "Complete printed reference range or criterion.",
    },
    "abnormal_flag": {
        "type": ["string", "null"],
        "description": "Explicit printed abnormal flag or symbol; never inferred.",
    },
    "method": {
        "type": ["string", "null"],
        "description": "Explicitly printed test methodology, otherwise null.",
    },
    "comment": {
        "type": ["string", "null"],
        "description": "Explicitly printed result-specific comment, otherwise null.",
    },
    "sample_type": {
        "type": ["string", "null"],
        "description": "Explicit specimen for this result, otherwise null.",
    },
}


LAB_REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "lab_name": NULLABLE_STRING,
        "report_date": {
            "type": ["string", "null"],
            "description": "Text explicitly printed for Report Date/Reporting Date only.",
        },
        "sample_type": NULLABLE_STRING,
        "document_equipment": {"type": "array", "items": {"type": "string"}},
        "document_method_context": {"type": "array", "items": {"type": "string"}},
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": RESULT_PROPERTIES,
                "required": list(RESULT_PROPERTIES),
                "additionalProperties": False,
            },
        },
        "unparsed_result_lines": {"type": "array", "items": {"type": "string"}},
        "extraction_warnings": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "lab_name",
        "report_date",
        "sample_type",
        "document_equipment",
        "document_method_context",
        "results",
        "unparsed_result_lines",
        "extraction_warnings",
    ],
    "additionalProperties": False,
}


def payload_shape_issues(payload: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    document_fields = set(LAB_REPORT_SCHEMA["required"])
    if set(payload) != document_fields:
        issues.append("document_fields_mismatch")
    for field in ("lab_name", "report_date", "sample_type"):
        if payload.get(field) is not None and not isinstance(payload.get(field), str):
            issues.append(f"invalid_{field}")
    for field in (
        "document_equipment",
        "document_method_context",
        "unparsed_result_lines",
        "extraction_warnings",
    ):
        if not isinstance(payload.get(field), list) or not all(
            isinstance(item, str) for item in payload.get(field, [])
        ):
            issues.append(f"invalid_{field}")
    results = payload.get("results")
    if not isinstance(results, list):
        return [*issues, "invalid_results"]
    required_result_fields = set(RESULT_PROPERTIES)
    for index, row in enumerate(results):
        if not isinstance(row, dict) or set(row) != required_result_fields:
            issues.append(f"result_{index}_fields_mismatch")
            continue
        issues.extend(_result_type_issues(index, row))
    return issues


def _result_type_issues(index: int, row: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    nullable_strings = {
        "panel_name",
        "raw_unit",
        "normalized_unit",
        "reference_text",
        "sample_type",
        "value_modifier",
        "abnormal_flag",
        "method",
        "comment",
    }
    for field in nullable_strings:
        if row[field] is not None and not isinstance(row[field], str):
            issues.append(f"result_{index}_invalid_{field}")
    for field in ("raw_row_text", "raw_name", "raw_value_text"):
        if not isinstance(row[field], str):
            issues.append(f"result_{index}_invalid_{field}")
    for field in ("raw_value", "reference_low", "reference_high"):
        value = row[field]
        if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool)):
            issues.append(f"result_{index}_invalid_{field}")
    if row["value_modifier"] not in {None, "<", "<=", ">", ">=", "~"}:
        issues.append(f"result_{index}_invalid_value_modifier")
    return issues
