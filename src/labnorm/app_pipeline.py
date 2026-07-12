from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

from .gemini_vision import GeminiVisionClient
from .normalization_service import (
    ProgressCallback,
    normalize_rows,
    stage_stats,
)


def run_image_pipeline(
    image: bytes,
    mime_type: str,
    *,
    fsli_path: str | Path,
    embedding_cache: str | Path,
    ocr_model: str = "gemma-4-26b-a4b-it",
    matcher_model: str = "gemini-3.5-flash",
    top_k: int = 10,
    progress: ProgressCallback | None = None,
    api_key: str,
) -> dict[str, Any]:
    started = time.monotonic()
    digest = hashlib.sha256(image).hexdigest()
    doc_id = f"web_{digest[:12]}"

    _notify(progress, "ocr", "Распознаем строки и структуру бланка", 0.08)
    stage_started = time.monotonic()
    ocr = GeminiVisionClient(
        model=ocr_model,
        timeout=300,
        max_retries=0,
        api_key=api_key,
    ).extract_bytes(image, mime_type)
    extraction = ocr.extraction
    ocr_usage = ocr.usage
    stages = [
        stage_stats(
            "ocr",
            "Распознавание изображения",
            ocr_model,
            time.monotonic() - stage_started,
            ocr_usage,
            requests=1,
            cache_hit=False,
        )
    ]

    rows = flatten_extraction(doc_id, extraction)
    if not rows:
        raise ValueError("На изображении не найдено ни одного лабораторного результата")
    document = {
        "doc_id": doc_id,
        "lab_name": extraction.get("lab_name"),
        "report_date": extraction.get("report_date"),
        "sample_type": extraction.get("sample_type"),
        "equipment": extraction.get("document_equipment") or [],
        "warnings": extraction.get("extraction_warnings") or [],
    }
    return normalize_rows(
        rows,
        fsli_path=fsli_path,
        embedding_cache=embedding_cache,
        document=document,
        matcher_model=matcher_model,
        top_k=top_k,
        progress=progress,
        api_key=api_key,
        initial_stages=stages,
        started=started,
    )


def flatten_extraction(doc_id: str, extraction: dict[str, Any]) -> list[dict[str, Any]]:
    equipment = "; ".join(extraction.get("document_equipment") or [])
    method_context = "; ".join(extraction.get("document_method_context") or [])
    return [
        {
            "doc_id": doc_id,
            "result_index": index,
            **{key: "" if value is None else value for key, value in row.items()},
            "document_sample_type": extraction.get("sample_type") or "",
            "document_equipment": equipment,
            "document_method_context": method_context,
            "row_issues": "[]",
            "under_review": False,
        }
        for index, row in enumerate(extraction["results"])
    ]


def _notify(callback, stage, message, value):
    if callback:
        callback(stage, message, min(1.0, value))
