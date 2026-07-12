from __future__ import annotations

import csv
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .document_matcher import DocumentMatcher, build_document_prompt, write_json
from .candidate_retrieval import retrieve_fsli_candidates
from .normalize import normalize_unit, normalize_unit_options
from .pricing import estimate_model_cost


ProgressCallback = Callable[[str, str, float], None]


def normalize_rows(
    rows: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    fsli_path: str | Path,
    embedding_cache: str | Path,
    query_cache_name: str,
    document: dict[str, Any],
    matcher_model: str = "gemini-3.5-flash",
    top_k: int = 10,
    progress: ProgressCallback | None = None,
    api_key: str | None = None,
    initial_stages: list[dict[str, Any]] | None = None,
    started: float | None = None,
) -> dict[str, Any]:
    pipeline_started = started or time.monotonic()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Не передано ни одного лабораторного результата")
    rows_path = root / "ocr_rows.csv"
    _write_csv(rows_path, rows)
    stages = list(initial_stages or [])

    _notify(progress, "embedding", "Ищем кандидатов в ФСЛИ", 0.32)
    stage_started = time.monotonic()
    embedding_dir = root / "embedding"
    embedding = retrieve_fsli_candidates(
        fsli_path=fsli_path,
        rows_path=rows_path,
        output_dir=embedding_dir,
        cache_dir=embedding_cache,
        top_k=20,
        query_cache_name=query_cache_name,
        progress=lambda stage, done, total: _embedding_progress(
            progress, stage, done, total
        ),
        api_key=api_key,
    )
    embedding_usage = {
        "prompt_tokens": embedding["new_prompt_tokens"],
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": embedding["new_prompt_tokens"],
    }
    stages.append(
        stage_stats(
            "embedding",
            "Поиск кандидатов ФСЛИ",
            embedding["model"],
            time.monotonic() - stage_started,
            embedding_usage,
            requests=embedding["new_api_requests"],
            cache_hit=embedding["cache_reused"],
        )
    )

    _notify(progress, "matcher", "Выбираем точные записи ФСЛИ", 0.72)
    retrieval_rows = _read_csv(embedding_dir / "retrieval_rows.csv")
    matcher_rows = [
        {"sample_index": index, **source, **retrieval}
        for index, (source, retrieval) in enumerate(
            zip(rows, retrieval_rows, strict=True), start=1
        )
    ]
    candidates = _read_csv(embedding_dir / "retrieval_top20.csv")
    prompt, allowed, candidates_by_row = build_document_prompt(
        matcher_rows, candidates, top_k=top_k
    )
    stage_started = time.monotonic()
    client = DocumentMatcher(matcher_model, api_key=api_key)
    matched = client.match(prompt, allowed)
    stages.append(
        stage_stats(
            "matcher",
            "Выбор результата",
            matcher_model,
            time.monotonic() - stage_started,
            matched["usage"],
            requests=client.request_count,
            retries=client.retry_count,
        )
    )

    result_rows = build_result_rows(
        matcher_rows, matched["decisions"], candidates_by_row
    )
    _write_csv(root / "normalized_results.csv", result_rows)
    result = {
        "document": document,
        "results": result_rows,
        "stats": _total_stats(stages, time.monotonic() - pipeline_started),
    }
    write_json(root / "result.json", result)
    _notify(progress, "done", "Готово", 1.0)
    return result


def build_result_rows(rows, decisions, candidates_by_row) -> list[dict[str, Any]]:
    source_by_id = {int(row["sample_index"]): row for row in rows}
    output = []
    for decision in decisions:
        row_id = decision["row_id"]
        source = source_by_id[row_id]
        by_id = {item["fsli_id"]: item for item in candidates_by_row[row_id]}
        selected = by_id.get(decision["selected_fsli_id"]) or {}
        source_unit = normalize_unit(source.get("normalized_unit") or source.get("raw_unit"))
        target_units = normalize_unit_options(selected.get("fsli_unit"))
        units_match = bool(selected and source_unit and source_unit in target_units)
        unit_status = (
            "not_selected"
            if not selected
            else "unit_missing"
            if not source_unit or not target_units
            else "normalized"
            if units_match
            else "unit_unverified"
        )
        alternatives = [
            by_id[value].get("full_name", value)
            for value in decision["alternative_fsli_ids"]
            if value in by_id
        ]
        output.append(
            {
                "row_id": row_id,
                "status": decision["status"],
                "raw_name": source["raw_name"],
                "raw_value": source.get("raw_value_text") or "",
                "raw_unit": source.get("raw_unit") or "",
                "reference": source.get("reference_text") or "",
                "normalized_name": selected.get("full_name", ""),
                "fsli_id": selected.get("fsli_id", ""),
                "loinc": selected.get("loinc", ""),
                "normalized_value": source.get("raw_value_text", "") if units_match else "",
                "standard_unit": source_unit if units_match else "; ".join(target_units),
                "unit_status": unit_status,
                "embedding_rank": selected.get("rank", ""),
                "alternatives": "; ".join(alternatives),
                "rationale": decision["rationale"],
            }
        )
    return output


def stage_stats(stage_id, name, model, duration, usage, **extra):
    normalized_usage = {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": int(usage.get("reasoning_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }
    return {
        "id": stage_id,
        "name": name,
        "model": model,
        "duration_seconds": round(duration, 2),
        "usage": normalized_usage,
        **estimate_model_cost(model, normalized_usage),
        **extra,
    }


def _total_stats(stages, duration):
    return {
        "duration_seconds": round(duration, 2),
        "total_tokens": sum(stage["usage"]["total_tokens"] for stage in stages),
        "estimated_cost_usd": round(
            sum(stage["estimated_cost_usd"] or 0 for stage in stages), 6
        ),
        "stages": stages,
    }


def _embedding_progress(callback, stage, done, total):
    base, span = (0.32, 0.28) if stage == "fsli_documents" else (0.60, 0.10)
    _notify(callback, "embedding", "Ищем кандидатов в ФСЛИ", base + span * done / total)


def _notify(callback, stage, message, value):
    if callback:
        callback(stage, message, min(1.0, value))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
