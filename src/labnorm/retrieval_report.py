from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

from .fsli import FsliTest


RESULT_FIELDS = [
    "ocr_row_index",
    "doc_id",
    "result_index",
    "raw_row_text",
    "raw_name",
    "raw_value_text",
    "panel_name",
    "raw_unit",
    "normalized_unit",
    "reference_text",
    "sample_type",
    "document_equipment",
    "document_method_context",
    "row_issues",
    "ocr_under_review",
    "query_id",
    "rank",
    "score",
    "fsli_id",
    "loinc",
    "full_name",
    "english_name",
    "short_name",
    "synonyms",
    "analyte",
    "specific_analyte",
    "measurement",
    "fsli_unit",
    "specimen",
    "method",
    "scale",
]

ROW_SUMMARY_FIELDS = [
    "ocr_row_index",
    "doc_id",
    "result_index",
    "raw_row_text",
    "raw_name",
    "raw_value_text",
    "panel_name",
    "raw_unit",
    "normalized_unit",
    "reference_text",
    "sample_type",
    "document_equipment",
    "document_method_context",
    "row_issues",
    "ocr_under_review",
    "query_id",
    "top1_fsli_id",
    "top1_name",
    "top1_score",
    "top2_fsli_id",
    "top2_name",
    "top2_score",
    "top1_top2_margin",
]


def write_retrieval_reports(
    output_dir: str | Path,
    rows: list[dict[str, str]],
    row_queries: list[str],
    records: list[FsliTest],
    query_positions: list[int],
    candidate_indices: Any,
    candidate_scores: Any,
) -> tuple[str, str]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    top_k = int(candidate_indices.shape[1])
    candidate_name = f"retrieval_top{top_k}.csv"
    row_name = "retrieval_rows.csv"
    _write_candidate_rows(
        root / candidate_name,
        rows,
        row_queries,
        records,
        query_positions,
        candidate_indices,
        candidate_scores,
    )
    _write_row_summaries(
        root / row_name,
        rows,
        row_queries,
        records,
        query_positions,
        candidate_indices,
        candidate_scores,
    )
    return candidate_name, row_name


def _write_candidate_rows(
    path: Path,
    rows: list[dict[str, str]],
    row_queries: list[str],
    records: list[FsliTest],
    query_positions: list[int],
    candidate_indices: Any,
    candidate_scores: Any,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for row_index, (row, query, query_position) in enumerate(
            zip(rows, row_queries, query_positions)
        ):
            for rank, (record_index, score) in enumerate(
                zip(candidate_indices[query_position], candidate_scores[query_position]),
                start=1,
            ):
                writer.writerow(
                    _candidate_row(
                        row_index,
                        row,
                        _query_id(query),
                        rank,
                        float(score),
                        records[int(record_index)],
                    )
                )


def _candidate_row(
    row_index: int,
    row: dict[str, str],
    query_id: str,
    rank: int,
    score: float,
    record: FsliTest,
) -> dict[str, Any]:
    return {
        **_source_fields(row_index, row, query_id),
        "rank": rank,
        "score": f"{score:.6f}",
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


def _write_row_summaries(
    path: Path,
    rows: list[dict[str, str]],
    row_queries: list[str],
    records: list[FsliTest],
    query_positions: list[int],
    candidate_indices: Any,
    candidate_scores: Any,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_SUMMARY_FIELDS)
        writer.writeheader()
        for row_index, (row, query, query_position) in enumerate(
            zip(rows, row_queries, query_positions)
        ):
            first = records[int(candidate_indices[query_position, 0])]
            second = records[int(candidate_indices[query_position, 1])]
            first_score = float(candidate_scores[query_position, 0])
            second_score = float(candidate_scores[query_position, 1])
            writer.writerow(
                {
                    **_source_fields(row_index, row, _query_id(query)),
                    "top1_fsli_id": first.fsli_id,
                    "top1_name": first.full_name,
                    "top1_score": f"{first_score:.6f}",
                    "top2_fsli_id": second.fsli_id,
                    "top2_name": second.full_name,
                    "top2_score": f"{second_score:.6f}",
                    "top1_top2_margin": f"{first_score - second_score:.6f}",
                }
            )


def _source_fields(row_index: int, row: dict[str, str], query_id: str) -> dict[str, Any]:
    return {
        "ocr_row_index": row_index,
        "doc_id": row["doc_id"],
        "result_index": row["result_index"],
        "raw_row_text": row["raw_row_text"],
        "raw_name": row["raw_name"],
        "raw_value_text": row["raw_value_text"],
        "panel_name": row["panel_name"],
        "raw_unit": row["raw_unit"],
        "normalized_unit": row.get("normalized_unit", ""),
        "reference_text": row["reference_text"],
        "sample_type": row["sample_type"] or row["document_sample_type"],
        "document_equipment": row.get("document_equipment", ""),
        "document_method_context": row.get("document_method_context", ""),
        "row_issues": row["row_issues"],
        "ocr_under_review": row["under_review"],
        "query_id": query_id,
    }


def _query_id(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
