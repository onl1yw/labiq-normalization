from labnorm.ocr_row_pipeline import run_ocr_row_pipeline


def test_structured_row_enters_shared_normalization_without_disk_or_ocr(monkeypatch) -> None:
    captured = {}

    def fake_normalize(rows, **kwargs):
        captured["rows"] = rows
        captured["kwargs"] = kwargs
        return {"results": [{"status": "match"}], "stats": {}}

    monkeypatch.setattr("labnorm.ocr_row_pipeline.normalize_rows", fake_normalize)
    payload = {
        "raw_row_text": "Лейкоциты | 6.79 | 10^9 кл/л | 3.90-10.00",
        "raw_name": "Лейкоциты",
        "raw_value_text": "6.79",
        "raw_unit": "10^9 кл/л",
        "reference_text": "3.90-10.00",
        "sample_type": "Кровь (ЭДТА)",
        "document_equipment": ["Mindray BC-6200"],
    }

    result = run_ocr_row_pipeline(
        payload,
        fsli_path="fsli.csv",
        embedding_cache="cache",
        api_key="secret",
    )

    row = captured["rows"][0]
    assert result["results"][0]["status"] == "match"
    assert row["normalized_unit"] == "10^9/L"
    assert row["document_equipment"] == "Mindray BC-6200"
    assert captured["kwargs"]["document"]["sample_type"] == "Кровь (ЭДТА)"
    assert captured["kwargs"]["api_key"] == "secret"
