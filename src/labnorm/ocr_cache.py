from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .document_matcher import write_json
from .extraction_schema import payload_shape_issues


SCHEMA_VERSION = "lossless-v2.3"


def load_ocr_cache(
    path: Path | None, digest: str, model: str
) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        value.get("source_image_sha256") != digest
        or value.get("model") != model
        or value.get("schema_version") != SCHEMA_VERSION
        or payload_shape_issues(value.get("extraction") or {})
    ):
        return None
    return value


def save_ocr_cache(
    path: Path,
    *,
    digest: str,
    model: str,
    extraction: dict[str, Any],
    response_id: str,
    usage: dict[str, Any],
) -> None:
    write_json(
        path,
        {
            "source_image_sha256": digest,
            "model": model,
            "schema_version": SCHEMA_VERSION,
            "extraction": extraction,
            "api": {"response_id": response_id, "usage": usage},
        },
    )
