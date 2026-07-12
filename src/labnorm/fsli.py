from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


ACTIVE_STATUS = "Актуальный"


@dataclass(frozen=True)
class FsliTest:
    fsli_id: str
    loinc: str
    full_name: str
    english_name: str
    short_name: str
    synonyms: str
    analyte: str
    specific_analyte: str
    measurement: str
    unit: str
    specimen: str
    time_characteristic: str
    method: str
    scale: str
    status: str
    group: str
    nmu: str

    @classmethod
    def from_row(cls, row: Mapping[str, str]) -> FsliTest:
        return cls(
            fsli_id=row["ID"].strip(),
            loinc=row["LOINC"].strip(),
            full_name=row["FULLNAME"].strip(),
            english_name=row["ENGLISHNAME"].strip(),
            short_name=row["SHORTNAME"].strip(),
            synonyms=row["SYNONYMS"].strip(),
            analyte=row["ANALYTE"].strip(),
            specific_analyte=row["SPECANALYTE"].strip(),
            measurement=row["MEASUREMENT"].strip(),
            unit=row["UNIT"].strip(),
            specimen=row["SPECIMEN"].strip(),
            time_characteristic=row["TIMECHAR"].strip(),
            method=row["METHODTYPE"].strip(),
            scale=row["SCALETYPE"].strip(),
            status=row["TESTSTATUS"].strip(),
            group=row["GROUP"].strip(),
            nmu=row["NMU"].strip(),
        )


def load_fsli(path: str | Path, active_only: bool = True) -> list[FsliTest]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        records = [FsliTest.from_row(row) for row in csv.DictReader(handle, delimiter=";")]
    if active_only:
        return [record for record in records if record.status == ACTIVE_STATUS]
    return records


def render_fsli_document(record: FsliTest) -> str:
    title = record.full_name or record.english_name or record.short_name or record.fsli_id
    fields = [
        ("english_name", record.english_name),
        ("short_name", record.short_name),
        ("synonyms", record.synonyms),
        ("analyte", record.analyte),
        ("specific_analyte", record.specific_analyte),
        ("measurement", record.measurement),
        ("specimen", record.specimen),
        ("unit", record.unit),
        ("method", record.method),
        ("scale", record.scale),
    ]
    body = "\n".join(f"{name}: {value}" for name, value in fields if value)
    return f"title: {title} | text:\n{body}"


def render_ocr_query(row: Mapping[str, Any], include_reference: bool = True) -> str:
    specimen = _first(row, "sample_type", "document_sample_type")
    fields = [
        ("test_name", row.get("raw_name", "")),
        ("panel", row.get("panel_name", "")),
        ("specimen", specimen),
        ("unit", row.get("normalized_unit") or row.get("raw_unit", "")),
    ]
    for field in ("document_equipment", "document_method_context"):
        if row.get(field, "").strip():
            fields.append((field, row[field]))
    if include_reference:
        fields.append(("reference_interval", _reference_interval(row)))
    fields.append(("method", row.get("method", "")))
    content = "\n".join(f"{name}: {_known(value)}" for name, value in fields)
    return f"task: search result | query:\n{content}"


def _reference_interval(row: Mapping[str, Any]) -> str:
    text = _text(row.get("reference_text"))
    if text:
        return text
    low = _text(row.get("reference_low"))
    high = _text(row.get("reference_high"))
    if low and high:
        return f"{low}-{high}"
    return low or high


def _first(row: Mapping[str, Any], *fields: str) -> str:
    return next((_text(row.get(field)) for field in fields if _text(row.get(field))), "")


def _known(value: Any) -> str:
    return _text(value) or "unknown"


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()
