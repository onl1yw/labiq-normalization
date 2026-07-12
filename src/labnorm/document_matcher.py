from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .google_genai_transport import GoogleApiError, GoogleGenerateContentTransport
from .matching_rules import MATCH_RULES


SOURCE_FIELDS = (
    "raw_name",
    "raw_value_text",
    "normalized_unit",
    "reference_text",
    "panel_name",
    "sample_type",
)
CANDIDATE_FIELDS = (
    "full_name",
    "english_name",
    "short_name",
    "analyte",
    "specimen",
    "fsli_unit",
    "method",
    "measurement",
)


SYSTEM_INSTRUCTION = """You normalize deidentified laboratory results to exact FSLI records.
Use shared document context, but make an independent decision for every row. Never mix adjacent
rows and never invent an identifier. Return only the JSON required by the response schema.
"""


class DocumentMatcher:
    def __init__(
        self,
        model: str,
        *,
        timeout: int = 600,
        max_retries: int = 2,
        api_key: str | None = None,
    ):
        self.model = model
        self.max_retries = max_retries
        self.retry_count = 0
        self.transport = GoogleGenerateContentTransport(
            model, timeout=timeout, min_request_interval=0, api_key=api_key
        )

    def match(self, prompt: str, allowed: dict[int, set[str]]) -> dict[str, Any]:
        payload = self._payload(prompt, sorted(allowed))
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                body = self.transport.generate(payload)
                decisions = _parse_decisions(body, allowed)
                return {
                    "model": body.get("modelVersion") or self.model,
                    "response_id": body.get("responseId") or "",
                    "decisions": decisions,
                    "usage": _usage(body.get("usageMetadata")),
                }
            except (GoogleApiError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise
                self.retry_count += 1
                retry_after = exc.retry_after if isinstance(exc, GoogleApiError) else None
                time.sleep(retry_after if retry_after is not None else min(8, 2**attempt))
        raise RuntimeError(f"Document matcher failed: {last_error}")

    @property
    def request_count(self) -> int:
        return self.transport.request_count

    def _payload(self, prompt: str, row_ids: list[int]) -> dict[str, Any]:
        return {
            "system_instruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generation_config": {
                "temperature": 0,
                "seed": 42,
                "max_output_tokens": 32768,
                "response_mime_type": "application/json",
                "response_json_schema": _response_schema(row_ids),
            },
        }


def build_document_prompt(
    rows: list[dict[str, str]],
    candidate_rows: list[dict[str, str]],
    *,
    top_k: int,
) -> tuple[str, dict[int, set[str]], dict[int, list[dict[str, str]]]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for candidate in candidate_rows:
        grouped[(candidate["ocr_row_index"], candidate["query_id"])].append(candidate)
    cases = []
    candidate_catalog = {}
    allowed = {}
    ordered_by_row = {}
    for source in rows:
        row_id = int(source["sample_index"])
        candidates = sorted(
            grouped[(source["ocr_row_index"], source["query_id"])],
            key=lambda item: int(item["rank"]),
        )[:top_k]
        random.Random(f"document:{source['query_id']}").shuffle(candidates)
        allowed[row_id] = {candidate["fsli_id"] for candidate in candidates}
        ordered_by_row[row_id] = candidates
        candidate_ids = []
        for candidate in candidates:
            candidate_id = candidate["fsli_id"]
            candidate_ids.append(candidate_id)
            candidate_catalog.setdefault(
                candidate_id,
                [candidate.get(field, "") for field in CANDIDATE_FIELDS],
            )
        cases.append([row_id, _source_payload(source), candidate_ids])
    context = {
        "specimen": _first(rows, "document_sample_type", "sample_type"),
        "equipment": _first(rows, "document_equipment"),
        "method_context": _first(rows, "document_method_context"),
        "panel_names": sorted({row["panel_name"] for row in rows if row["panel_name"]}),
        "row_count": len(rows),
    }
    prompt = "\n".join(
        [
            "Normalize every row in this deidentified laboratory report to FSLI.",
            MATCH_RULES,
            "A printed equipment name is supporting context, but does not prove an exact named "
            "measurement method. If the method is not explicitly printed and otherwise plausible "
            "candidates differ only by method, return ambiguous.",
            "Return exactly one decision for every row_id.",
            "Write rationale in one short Russian sentence and name the missing or conflicting "
            "evidence when status is ambiguous or no_match.",
            f"SOURCE_FIELD_ORDER={json.dumps(SOURCE_FIELDS)}",
            f"CANDIDATE_FIELD_ORDER={json.dumps(CANDIDATE_FIELDS)}",
            "DOCUMENT_CONTEXT=" + _compact_json(context),
            "CANDIDATE_CATALOG=" + _compact_json(candidate_catalog),
            "ROWS=[row_id, source_values, unordered_candidate_ids]",
            "ROW_DATA=" + _compact_json(cases),
        ]
    )
    return prompt, allowed, ordered_by_row


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


def _source_payload(row: dict[str, str]) -> list[str]:
    return [
        row.get(field, "") or row.get("raw_unit", "")
        if field == "normalized_unit"
        else row.get(field, "")
        for field in SOURCE_FIELDS
    ]


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _first(rows: list[dict[str, str]], *fields: str) -> str:
    for row in rows:
        for field in fields:
            if row.get(field):
                return row[field]
    return ""


def _response_schema(row_ids: list[int]) -> dict[str, Any]:
    decision = {
        "type": "object",
        "properties": {
            "row_id": {"type": "integer"},
            "status": {"type": "string", "enum": ["match", "ambiguous", "no_match"]},
            "selected_fsli_id": {"type": ["string", "null"]},
            "alternative_fsli_ids": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 3,
            },
            "rationale": {"type": "string"},
        },
        "required": [
            "row_id",
            "status",
            "selected_fsli_id",
            "alternative_fsli_ids",
            "rationale",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "decisions": {
                "type": "array",
                "items": decision,
            }
        },
        "required": ["decisions"],
        "additionalProperties": False,
    }


def _parse_decisions(body: dict[str, Any], allowed: dict[int, set[str]]) -> list[dict[str, Any]]:
    candidate = (body.get("candidates") or [{}])[0]
    if candidate.get("finishReason") != "STOP":
        raise ValueError(f"generation ended with {candidate.get('finishReason')}")
    texts = [
        part["text"]
        for part in (candidate.get("content") or {}).get("parts") or []
        if "text" in part and not part.get("thought")
    ]
    payload = json.loads("".join(texts))
    decisions = payload["decisions"]
    if {item["row_id"] for item in decisions} != set(allowed) or len(decisions) != len(allowed):
        raise ValueError("response must contain every row_id exactly once")
    for item in decisions:
        row_allowed = allowed[item["row_id"]]
        selected = item["selected_fsli_id"]
        alternatives = item["alternative_fsli_ids"]
        if item["status"] == "match" and selected not in row_allowed:
            raise ValueError(f"row {item['row_id']} selected an invalid ID")
        if item["status"] != "match" and selected is not None:
            raise ValueError(f"row {item['row_id']} selected an ID for {item['status']}")
        if any(value not in row_allowed for value in alternatives):
            raise ValueError(f"row {item['row_id']} returned an invalid alternative")
    return sorted(decisions, key=lambda item: item["row_id"])


def _usage(raw: Any) -> dict[str, int]:
    value = raw if isinstance(raw, dict) else {}
    return {
        "prompt_tokens": int(value.get("promptTokenCount") or 0),
        "completion_tokens": int(value.get("candidatesTokenCount") or 0),
        "reasoning_tokens": int(value.get("thoughtsTokenCount") or 0),
        "total_tokens": int(value.get("totalTokenCount") or 0),
    }
