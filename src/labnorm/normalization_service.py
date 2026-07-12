from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .document_matcher import DocumentMatcher, build_document_prompt
from .fsli import FsliTest, load_fsli, render_fsli_document, render_ocr_query
from .gemini_embeddings import GeminiEmbeddingClient
from .normalize import normalize_unit, normalize_unit_options
from .pricing import estimate_model_cost
from .vector_index import cosine_top_k


ProgressCallback = Callable[[str, str, float], None]


def normalize_rows(
    rows: list[dict[str, Any]],
    *,
    fsli_path: str | Path,
    embedding_cache: str | Path,
    document: dict[str, Any],
    matcher_model: str = "gemini-3.5-flash",
    top_k: int = 10,
    progress: ProgressCallback | None = None,
    api_key: str,
    initial_stages: list[dict[str, Any]] | None = None,
    started: float | None = None,
) -> dict[str, Any]:
    pipeline_started = started or time.monotonic()
    if not rows:
        raise ValueError("Не передано ни одного лабораторного результата")
    stages = list(initial_stages or [])

    _notify(progress, "embedding", "Ищем кандидатов в ФСЛИ", 0.32)
    stage_started = time.monotonic()
    matcher_rows, candidates, embedding = _retrieve_candidates(
        rows,
        fsli_path=fsli_path,
        cache_dir=embedding_cache,
        top_k=20,
        progress=progress,
        api_key=api_key,
    )
    embedding_usage = {
        "prompt_tokens": embedding["prompt_tokens"],
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": embedding["prompt_tokens"],
    }
    stages.append(
        stage_stats(
            "embedding",
            "Поиск кандидатов ФСЛИ",
            embedding["model"],
            time.monotonic() - stage_started,
            embedding_usage,
            requests=embedding["api_requests"],
            cache_hit=embedding["reference_cache_hit"],
        )
    )

    _notify(progress, "matcher", "Выбираем точные записи ФСЛИ", 0.72)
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
    result = {
        "document": document,
        "results": result_rows,
        "stats": _total_stats(stages, time.monotonic() - pipeline_started),
    }
    _notify(progress, "done", "Готово", 1.0)
    return result


def _retrieve_candidates(
    rows: list[dict[str, Any]],
    *,
    fsli_path: str | Path,
    cache_dir: str | Path,
    top_k: int,
    progress: ProgressCallback | None,
    api_key: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    records = load_fsli(fsli_path)
    if top_k > len(records):
        raise ValueError("FSLI catalog contains fewer records than requested candidates")
    documents = [render_fsli_document(record) for record in records]
    queries = [render_ocr_query(row) for row in rows]
    unique_queries, query_positions = _deduplicate(queries)
    client = GeminiEmbeddingClient(api_key=api_key)

    document_vectors = client.embed_cached(
        documents,
        cache_dir,
        "fsli_documents",
        lambda done, total: _embedding_progress(progress, "fsli_documents", done, total),
    )
    document_requests = client.request_count
    query_vectors = _embed_queries(client, unique_queries, progress)
    indices, scores = cosine_top_k(query_vectors, document_vectors, top_k)

    matcher_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for row_index, (row, query, query_position) in enumerate(
        zip(rows, queries, query_positions, strict=True)
    ):
        source = _source_fields(row_index, row, _query_id(query))
        matcher_rows.append({"sample_index": row_index + 1, **row, **source})
        for rank, (record_index, score) in enumerate(
            zip(indices[query_position], scores[query_position], strict=True), start=1
        ):
            candidates.append(
                {
                    **source,
                    "rank": rank,
                    "score": f"{float(score):.6f}",
                    **_record_fields(records[int(record_index)]),
                }
            )
    return matcher_rows, candidates, {
        "model": client.model,
        "api_requests": client.request_count,
        "prompt_tokens": client.prompt_tokens,
        "reference_cache_hit": document_requests == 0,
    }


def _embed_queries(
    client: GeminiEmbeddingClient,
    queries: list[str],
    progress: ProgressCallback | None,
) -> np.ndarray:
    matrices = []
    completed = 0
    for offset in range(0, len(queries), client.batch_size):
        batch = queries[offset : offset + client.batch_size]
        matrices.append(client.embed_batch(batch))
        completed += len(batch)
        _embedding_progress(progress, "ocr_queries", completed, len(queries))
    return np.concatenate(matrices, axis=0)


def _deduplicate(values: list[str]) -> tuple[list[str], list[int]]:
    unique: list[str] = []
    positions: list[int] = []
    by_value: dict[str, int] = {}
    for value in values:
        if value not in by_value:
            by_value[value] = len(unique)
            unique.append(value)
        positions.append(by_value[value])
    return unique, positions


def _source_fields(row_index: int, row: dict[str, Any], query_id: str) -> dict[str, Any]:
    return {
        "ocr_row_index": row_index,
        "doc_id": row["doc_id"],
        "result_index": row["result_index"],
        "raw_row_text": row["raw_row_text"],
        "raw_name": row["raw_name"],
        "raw_value_text": row["raw_value_text"],
        "panel_name": row.get("panel_name") or "",
        "raw_unit": row.get("raw_unit") or "",
        "normalized_unit": row.get("normalized_unit") or "",
        "reference_text": row.get("reference_text") or "",
        "sample_type": row.get("sample_type") or row.get("document_sample_type") or "",
        "document_equipment": row.get("document_equipment") or "",
        "document_method_context": row.get("document_method_context") or "",
        "row_issues": row.get("row_issues") or "[]",
        "ocr_under_review": row.get("under_review", False),
        "query_id": query_id,
    }


def _record_fields(record: FsliTest) -> dict[str, str]:
    return {
        "fsli_id": record.fsli_id,
        "loinc": record.loinc,
        "full_name": record.full_name,
        "english_name": record.english_name,
        "short_name": record.short_name,
        "synonyms": record.synonyms,
        "analyte": record.analyte,
        "specific_analyte": record.specific_analyte,
        "measurement": record.measurement,
        "fsli_unit": record.unit,
        "specimen": record.specimen,
        "method": record.method,
        "scale": record.scale,
    }


def _query_id(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]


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
