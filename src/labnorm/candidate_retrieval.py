from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .fsli import load_fsli, render_fsli_document, render_ocr_query
from .gemini_embeddings import GeminiEmbeddingClient
from .retrieval_report import write_retrieval_reports
from .vector_index import cosine_top_k


ProgressCallback = Callable[[str, int, int], None]

def retrieve_fsli_candidates(
    fsli_path: str | Path,
    rows_path: str | Path,
    output_dir: str | Path,
    cache_dir: str | Path,
    top_k: int = 5,
    include_reference: bool = True,
    dimension: int = 3072,
    batch_size: int = 100,
    query_cache_name: str | None = None,
    progress: ProgressCallback | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    if top_k < 2:
        raise ValueError("top_k must be at least 2 for margin reporting")
    records = load_fsli(fsli_path)
    rows = _read_rows(rows_path)
    documents = [render_fsli_document(record) for record in records]
    row_queries = [render_ocr_query(row, include_reference) for row in rows]
    unique_queries, query_positions = _deduplicate(row_queries)

    client = GeminiEmbeddingClient(
        dimension=dimension,
        batch_size=batch_size,
        api_key=api_key,
    )
    document_vectors = client.embed_cached(
        documents,
        cache_dir,
        "fsli_documents",
        _progress_adapter(progress, "fsli_documents"),
    )
    query_vectors = client.embed_cached(
        unique_queries,
        cache_dir,
        query_cache_name
        or (
            "ocr_queries_with_reference"
            if include_reference
            else "ocr_queries_without_reference"
        ),
        _progress_adapter(progress, "ocr_queries"),
    )
    candidate_indices, candidate_scores = cosine_top_k(query_vectors, document_vectors, top_k)

    candidate_output, row_output = write_retrieval_reports(
        output_dir,
        rows,
        row_queries,
        records,
        query_positions,
        candidate_indices,
        candidate_scores,
    )
    output_root = Path(output_dir)
    summary = {
        "model": client.model,
        "dimension": dimension,
        "fsli_records": len(records),
        "ocr_rows": len(rows),
        "unique_queries": len(unique_queries),
        "top_k": top_k,
        "include_reference": include_reference,
        "new_api_requests": client.request_count,
        "new_prompt_tokens": client.prompt_tokens,
        "new_paid_list_cost_usd": round(client.prompt_tokens * 0.20 / 1_000_000, 6),
        "cache_reused": client.request_count == 0,
        "candidate_output": candidate_output,
        "row_output": row_output,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _deduplicate(values: list[str]) -> tuple[list[str], list[int]]:
    unique: list[str] = []
    positions: list[int] = []
    by_value: dict[str, int] = {}
    for value in values:
        position = by_value.get(value)
        if position is None:
            position = len(unique)
            by_value[value] = position
            unique.append(value)
        positions.append(position)
    return unique, positions


def _progress_adapter(
    callback: ProgressCallback | None,
    stage: str,
) -> Callable[[int, int], None] | None:
    if callback is None:
        return None
    return lambda completed, total: callback(stage, completed, total)
