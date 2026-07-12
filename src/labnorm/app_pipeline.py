from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

from .document_matcher import write_json
from .gemini_vision import GeminiVisionClient
from .normalization_service import (
    ProgressCallback,
    normalize_rows,
    stage_stats,
)
from .ocr_cache import SCHEMA_VERSION, load_ocr_cache, save_ocr_cache


def run_image_pipeline(
    image_path: str | Path,
    output_dir: str | Path,
    *,
    fsli_path: str | Path,
    embedding_cache: str | Path,
    ocr_cache: str | Path | None = None,
    ocr_model: str = "gemma-4-26b-a4b-it",
    matcher_model: str = "gemini-3.5-flash",
    top_k: int = 10,
    progress: ProgressCallback | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    image = Path(image_path)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    doc_id = f"web_{digest[:12]}"

    _notify(progress, "ocr", "Распознаем строки и структуру бланка", 0.08)
    stage_started = time.monotonic()
    cache_path = Path(ocr_cache) / f"{digest}.json" if ocr_cache else None
    cached_ocr = load_ocr_cache(cache_path, digest, ocr_model)
    if cached_ocr:
        extraction = cached_ocr["extraction"]
        response_id = cached_ocr["api"].get("response_id", "")
        ocr_usage: dict[str, Any] = {}
        ocr_requests = 0
    else:
        ocr = GeminiVisionClient(
            model=ocr_model,
            timeout=300,
            max_retries=0,
            api_key=api_key,
        ).extract(image)
        extraction = ocr.extraction
        response_id = ocr.response_id
        ocr_usage = ocr.usage
        ocr_requests = 1
        if cache_path:
            save_ocr_cache(
                cache_path,
                digest=digest,
                model=ocr_model,
                extraction=extraction,
                response_id=response_id,
                usage=ocr_usage,
            )
    stages = [
        stage_stats(
            "ocr",
            "Распознавание изображения",
            ocr_model,
            time.monotonic() - stage_started,
            ocr_usage,
            requests=ocr_requests,
            cache_hit=bool(cached_ocr),
        )
    ]
    write_json(
        root / "structured_ocr.json",
        {
            "doc_id": doc_id,
            "source_image_sha256": digest,
            "model": ocr_model,
            "schema_version": SCHEMA_VERSION,
            "extraction": extraction,
            "api": {
                "response_id": response_id,
                "usage": ocr_usage,
                "cache_hit": bool(cached_ocr),
            },
        },
    )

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
        root,
        fsli_path=fsli_path,
        embedding_cache=embedding_cache,
        query_cache_name=f"web_{digest[:12]}_queries",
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
            **row,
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
