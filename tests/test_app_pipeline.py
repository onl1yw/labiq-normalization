from types import SimpleNamespace

from labnorm.app_pipeline import run_image_pipeline
from labnorm.normalization_service import build_result_rows


def test_result_rows_keep_ambiguous_candidate_unselected() -> None:
    rows = [_source_row(1, "СОЭ", "5", "мм/ч")]
    candidates = {
        1: [
            _candidate("101", "СОЭ по Вестергрену", "mm/h"),
            _candidate("102", "СОЭ по Панченкову", "mm/h"),
        ]
    }
    decisions = [
        {
            "row_id": 1,
            "status": "ambiguous",
            "selected_fsli_id": None,
            "alternative_fsli_ids": ["101", "102"],
            "rationale": "Метод не указан.",
        }
    ]

    result = build_result_rows(rows, decisions, candidates)[0]

    assert result["fsli_id"] == ""
    assert result["normalized_name"] == ""
    assert result["unit_status"] == "not_selected"
    assert "Вестергрену" in result["alternatives"]


def test_result_rows_normalize_equivalent_unit_spelling() -> None:
    rows = [_source_row(1, "Гемоглобин", "161", "г/л")]
    candidates = {1: [_candidate("201", "Гемоглобин в крови", "g/L")]}
    decisions = [
        {
            "row_id": 1,
            "status": "match",
            "selected_fsli_id": "201",
            "alternative_fsli_ids": [],
            "rationale": "Совместимые показатель и единица.",
        }
    ]

    result = build_result_rows(rows, decisions, candidates)[0]

    assert result["normalized_value"] == "161"
    assert result["standard_unit"] == "g/L"
    assert result["unit_status"] == "normalized"


def test_result_rows_use_model_unit_notation_and_fsli_options() -> None:
    rows = [_source_row(1, "Лейкоциты", "6.79", "10^9 кл/л")]
    rows[0]["normalized_unit"] = "10^9/L"
    candidates = {1: [_candidate("301", "Лейкоциты в крови", "10^9/L; 10^3/uL")]}
    decisions = [
        {
            "row_id": 1,
            "status": "match",
            "selected_fsli_id": "301",
            "alternative_fsli_ids": [],
            "rationale": "Совместимые показатель и единица.",
        }
    ]

    result = build_result_rows(rows, decisions, candidates)[0]

    assert result["normalized_value"] == "6.79"
    assert result["standard_unit"] == "10^9/L"
    assert result["unit_status"] == "normalized"


def test_result_rows_accept_one_of_multiple_fsli_units() -> None:
    rows = [_source_row(1, "MCHC", "332", "г/л")]
    rows[0]["normalized_unit"] = "g/L"
    candidates = {1: [_candidate("401", "MCHC", "г/л; г/дл")]}
    decisions = [
        {
            "row_id": 1,
            "status": "match",
            "selected_fsli_id": "401",
            "alternative_fsli_ids": [],
            "rationale": "Единица входит в допустимый список.",
        }
    ]

    result = build_result_rows(rows, decisions, candidates)[0]

    assert result["standard_unit"] == "g/L"
    assert result["unit_status"] == "normalized"


def test_image_pipeline_keeps_ocr_in_memory_and_uses_shared_normalizer(monkeypatch) -> None:
    extraction = {
        "lab_name": "Lab",
        "report_date": None,
        "sample_type": "Кровь",
        "document_equipment": ["Analyzer"],
        "document_method_context": [],
        "extraction_warnings": [],
        "results": [
            {
                "raw_row_text": "Гемоглобин | 161 | г/л",
                "raw_name": "Гемоглобин",
                "raw_value_text": "161",
                "raw_unit": "г/л",
            }
        ],
    }
    class FakeVisionClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def extract_bytes(self, image, mime_type):
            assert image == b"image"
            assert mime_type == "image/jpeg"
            return SimpleNamespace(extraction=extraction, usage={"total_tokens": 3})

    monkeypatch.setattr("labnorm.app_pipeline.GeminiVisionClient", FakeVisionClient)
    captured = {}

    def fake_normalize(rows, **kwargs):
        captured["rows"] = rows
        captured["kwargs"] = kwargs
        return {"results": [{"status": "match"}], "stats": {}}

    monkeypatch.setattr("labnorm.app_pipeline.normalize_rows", fake_normalize)

    result = run_image_pipeline(
        b"image",
        "image/jpeg",
        fsli_path="fsli.csv",
        embedding_cache="embedding",
        api_key="private-key-value-12345",
    )

    assert result["results"][0]["status"] == "match"
    assert captured["rows"][0]["raw_name"] == "Гемоглобин"
    assert captured["kwargs"]["document"]["equipment"] == ["Analyzer"]
    assert captured["kwargs"]["initial_stages"][0]["id"] == "ocr"
    assert captured["kwargs"]["initial_stages"][0]["cache_hit"] is False


def _source_row(row_id, name, value, unit):
    return {
        "sample_index": row_id,
        "raw_name": name,
        "raw_value_text": value,
        "raw_unit": unit,
        "reference_text": "",
    }


def _candidate(fsli_id, name, unit):
    return {
        "fsli_id": fsli_id,
        "full_name": name,
        "fsli_unit": unit,
        "loinc": "",
        "rank": "1",
    }
