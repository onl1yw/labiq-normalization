import numpy as np

from labnorm.fsli import FsliTest
from labnorm.normalization_service import _retrieve_candidates, normalize_rows


def test_online_retrieval_caches_only_reference_documents(monkeypatch, tmp_path) -> None:
    records = [_record("fsli-1", "Гемоглобин"), _record("fsli-2", "Гематокрит")]
    calls = {"cached": [], "uncached": []}

    class FakeEmbeddingClient:
        model = "gemini-embedding-2"
        batch_size = 100

        def __init__(self, api_key):
            assert api_key == "caller-key"
            self.request_count = 0
            self.prompt_tokens = 0

        def embed_cached(self, texts, cache_dir, cache_name, progress):
            calls["cached"].append((texts, cache_dir, cache_name))
            progress(len(texts), len(texts))
            return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

        def embed_batch(self, texts):
            calls["uncached"].append(texts)
            self.request_count += 1
            self.prompt_tokens += 7
            return np.asarray([[1.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr("labnorm.normalization_service.load_fsli", lambda path: records)
    monkeypatch.setattr(
        "labnorm.normalization_service.GeminiEmbeddingClient", FakeEmbeddingClient
    )
    rows, candidates, stats = _retrieve_candidates(
        [_row()],
        fsli_path="fsli.csv",
        cache_dir=tmp_path / "reference-cache",
        top_k=2,
        progress=None,
        api_key="caller-key",
    )

    assert calls["cached"][0][2] == "fsli_documents"
    assert all(text.startswith("title:") for text in calls["cached"][0][0])
    assert len(calls["uncached"]) == 1
    assert "test_name: Гемоглобин" in calls["uncached"][0][0]
    assert rows[0]["query_id"]
    assert [candidate["fsli_id"] for candidate in candidates] == ["fsli-1", "fsli-2"]
    assert stats == {
        "model": "gemini-embedding-2",
        "api_requests": 1,
        "prompt_tokens": 7,
        "reference_cache_hit": True,
    }


def test_in_memory_retrieval_output_flows_directly_into_document_matcher(
    monkeypatch, tmp_path
) -> None:
    matcher_rows = [{"sample_index": 1, **_row(), "ocr_row_index": 0, "query_id": "q1"}]
    candidates = [
        {
            "ocr_row_index": 0,
            "query_id": "q1",
            "rank": 1,
            "fsli_id": "fsli-1",
            "full_name": "Гемоглобин",
            "english_name": "Hemoglobin",
            "short_name": "Hb",
            "analyte": "Гемоглобин",
            "specimen": "Кровь",
            "fsli_unit": "g/L",
            "method": "",
            "measurement": "",
            "loinc": "",
        }
    ]
    stats = {
        "model": "gemini-embedding-2",
        "api_requests": 1,
        "prompt_tokens": 7,
        "reference_cache_hit": True,
    }
    monkeypatch.setattr(
        "labnorm.normalization_service._retrieve_candidates",
        lambda *args, **kwargs: (matcher_rows, candidates, stats),
    )

    class FakeMatcher:
        request_count = 1
        retry_count = 0

        def __init__(self, model, api_key):
            assert api_key == "caller-key"

        def match(self, prompt, allowed):
            assert "Гемоглобин" in prompt
            assert allowed == {1: {"fsli-1"}}
            return {
                "decisions": [
                    {
                        "row_id": 1,
                        "status": "match",
                        "selected_fsli_id": "fsli-1",
                        "alternative_fsli_ids": [],
                        "rationale": "Совместимый показатель.",
                    }
                ],
                "usage": {"total_tokens": 3},
            }

    monkeypatch.setattr("labnorm.normalization_service.DocumentMatcher", FakeMatcher)

    result = normalize_rows(
        [_row()],
        fsli_path="fsli.csv",
        embedding_cache=tmp_path / "reference-cache",
        document={"doc_id": "doc-1"},
        api_key="caller-key",
    )

    assert result["results"][0]["fsli_id"] == "fsli-1"
    assert result["results"][0]["normalized_value"] == "161"
    assert result["stats"]["total_tokens"] == 10


def _record(fsli_id: str, name: str) -> FsliTest:
    return FsliTest(
        fsli_id=fsli_id,
        loinc="",
        full_name=name,
        english_name="",
        short_name="",
        synonyms="",
        analyte=name,
        specific_analyte="",
        measurement="",
        unit="g/L",
        specimen="Кровь",
        time_characteristic="",
        method="",
        scale="",
        status="Актуальный",
        group="",
        nmu="",
    )


def _row() -> dict[str, object]:
    return {
        "doc_id": "doc-1",
        "result_index": 0,
        "raw_row_text": "Гемоглобин | 161 | г/л",
        "raw_name": "Гемоглобин",
        "raw_value_text": "161",
        "panel_name": "ОАК",
        "raw_unit": "г/л",
        "normalized_unit": "g/L",
        "reference_text": "",
        "sample_type": "Кровь",
        "document_sample_type": "Кровь",
        "document_equipment": "",
        "document_method_context": "",
        "row_issues": "[]",
        "under_review": False,
    }
