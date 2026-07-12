from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .document_matcher import write_json
from .normalization_service import ProgressCallback, normalize_rows
from .normalize import normalize_unit


def run_ocr_row_pipeline(
    payload: dict[str, Any],
    output_dir: str | Path,
    *,
    fsli_path: str | Path,
    embedding_cache: str | Path,
    matcher_model: str = "gemini-3.5-flash",
    top_k: int = 10,
    progress: ProgressCallback | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    doc_id = f"ocr_row_{digest[:12]}"
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "input_ocr_row.json", payload)

    row = _pipeline_row(doc_id, payload)
    document = {
        "doc_id": doc_id,
        "sample_type": payload.get("document_sample_type") or payload.get("sample_type"),
        "equipment": payload.get("document_equipment") or [],
        "warnings": [],
    }
    return normalize_rows(
        [row],
        root,
        fsli_path=fsli_path,
        embedding_cache=embedding_cache,
        query_cache_name=f"ocr_row_{digest[:12]}_queries",
        document=document,
        matcher_model=matcher_model,
        top_k=top_k,
        progress=progress,
        api_key=api_key,
    )


def _pipeline_row(doc_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    def text(field: str) -> str:
        return _text(payload.get(field))

    raw_unit = text("raw_unit")
    normalized_unit = text("normalized_unit") or normalize_unit(raw_unit)
    return {
        "doc_id": doc_id,
        "result_index": 0,
        "raw_row_text": text("raw_row_text"),
        "raw_name": text("raw_name"),
        "raw_value_text": text("raw_value_text"),
        "raw_value": text("raw_value"),
        "value_modifier": text("value_modifier"),
        "panel_name": text("panel_name"),
        "raw_unit": raw_unit,
        "normalized_unit": normalized_unit,
        "reference_low": text("reference_low"),
        "reference_high": text("reference_high"),
        "reference_text": text("reference_text"),
        "abnormal_flag": text("abnormal_flag"),
        "method": text("method"),
        "comment": text("comment"),
        "sample_type": text("sample_type"),
        "document_sample_type": text("document_sample_type"),
        "document_equipment": "; ".join(payload.get("document_equipment") or []),
        "document_method_context": "; ".join(
            payload.get("document_method_context") or []
        ),
        "row_issues": "[]",
        "under_review": False,
    }


def _text(value: Any) -> str:
    return "" if value is None else str(value)
