from labnorm.ocr_cache import load_ocr_cache, save_ocr_cache


def test_ocr_cache_requires_matching_image_and_model(tmp_path) -> None:
    path = tmp_path / "ocr.json"
    save_ocr_cache(
        path,
        digest="image-a",
        model="gemma-4-31b-it",
        extraction=_empty_extraction(),
        response_id="response-1",
        usage={"total_tokens": 10},
    )

    assert load_ocr_cache(path, "image-a", "gemma-4-31b-it") is not None
    assert load_ocr_cache(path, "image-b", "gemma-4-31b-it") is None
    assert load_ocr_cache(path, "image-a", "another-model") is None


def test_ocr_cache_rejects_invalid_extraction(tmp_path) -> None:
    path = tmp_path / "ocr.json"
    save_ocr_cache(
        path,
        digest="image-a",
        model="gemma-4-31b-it",
        extraction={},
        response_id="response-1",
        usage={},
    )

    assert load_ocr_cache(path, "image-a", "gemma-4-31b-it") is None


def _empty_extraction():
    return {
        "lab_name": None,
        "report_date": None,
        "sample_type": None,
        "document_equipment": [],
        "document_method_context": [],
        "results": [],
        "unparsed_result_lines": [],
        "extraction_warnings": [],
    }
