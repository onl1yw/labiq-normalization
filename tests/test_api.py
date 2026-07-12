import pytest
from fastapi.testclient import TestClient

import labnorm.api as api_module
from labnorm.api import create_app
from labnorm.web_jobs import JobCapacityError


JOB_ID = "a4a7f312bb484a16a44f02a61c155ba8"


class FakeStore:
    def __init__(self) -> None:
        self.submission = None
        self.ocr_row_submission = None
        self.acknowledged = []
        self.job = {
            "id": JOB_ID,
            "filename": "report.jpg",
            "input_type": "image",
            "status": "completed",
            "stage": "done",
            "message": "Done",
            "progress": 1.0,
            "created_at": 1.0,
            "updated_at": 2.0,
            "result": {"results": [{"raw_name": "Hemoglobin", "raw_value": "161"}]},
            "error": None,
        }

    def submit(self, content, mime_type, filename, api_key, idempotency_key=None):
        self.submission = (content, mime_type, filename, api_key, idempotency_key)
        return self.job["id"]

    def submit_ocr_row(self, row, api_key, idempotency_key=None):
        self.ocr_row_submission = (row, api_key, idempotency_key)
        return self.job["id"]

    def get(self, job_id):
        return self.job if job_id == self.job["id"] else None

    def acknowledge(self, job_id):
        if job_id != self.job["id"]:
            return False
        self.acknowledged.append(job_id)
        return True


def test_cloud_runtime_fails_closed_without_complete_reference_cache(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LABNORM_ROOT", str(tmp_path))
    monkeypatch.setenv("LABNORM_REQUIRE_REFERENCE_CACHE", "1")
    monkeypatch.setattr(api_module, "load_fsli", lambda _path: [object()])
    monkeypatch.setattr(api_module, "render_fsli_document", lambda _record: "document")
    monkeypatch.setattr(api_module, "embedding_cache_is_complete", lambda *args: False)

    with pytest.raises(RuntimeError, match="missing, incomplete, or stale"):
        api_module.build_job_store()


def test_raw_image_api_status_acknowledgement_and_docs() -> None:
    store = FakeStore()
    with TestClient(create_app(store)) as client:
        response = client.post(
            "/api/v1/jobs/image",
            content=b"\xff\xd8\xffimage",
            headers={"Content-Type": "image/jpeg", "X-Gemini-Api-Key": "x" * 30},
        )

        assert response.status_code == 202
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == {
            "job_id": JOB_ID,
            "input_type": "image",
            "status": "queued",
            "status_url": f"/api/v1/jobs/{JOB_ID}",
            "csv_url": f"/api/v1/jobs/{JOB_ID}/results.csv",
        }
        assert store.submission == (
            b"\xff\xd8\xffimage",
            "image/jpeg",
            "report.jpg",
            "x" * 30,
            None,
        )
        status_response = client.get(response.json()["status_url"])
        assert status_response.json()["status"] == "completed"
        assert status_response.headers["cache-control"] == "no-store"
        assert status_response.headers["content-security-policy"] == "frame-ancestors 'none'"
        assert status_response.headers["x-content-type-options"] == "nosniff"
        csv_response = client.get(response.json()["csv_url"])
        assert csv_response.status_code == 200
        assert "Hemoglobin,161" in csv_response.text
        assert client.delete(response.json()["status_url"]).status_code == 204
        assert store.acknowledged == [JOB_ID]
        assert client.get("/api/docs").status_code == 200
        ready_response = client.get("/api/ready")
        assert ready_response.status_code == 200
        assert ready_response.json() == {"status": "ready"}
        assert ready_response.headers["cache-control"] == "no-store"
        openapi = client.get("/api/openapi.json").json()
        assert openapi["info"]["version"] == "1.2.0"
        assert "/api/v1/jobs/image" in openapi["paths"]
        assert "/api/v1/jobs/ocr-row" in openapi["paths"]
        assert "delete" in openapi["paths"]["/api/v1/jobs/{job_id}"]
        assert "/api/v1/jobs/{job_id}/results.csv" in openapi["paths"]


def test_multipart_and_legacy_image_uploads_remain_compatible() -> None:
    store = FakeStore()
    headers = {"X-Gemini-Api-Key": "x" * 30, "Idempotency-Key": "upload-12345678"}
    with TestClient(create_app(store)) as client:
        response = client.post(
            "/api/v1/jobs/image",
            files={"file": ("patient.jpg", b"\xff\xd8\xffimage", "image/jpeg")},
            headers=headers,
        )
        legacy = client.post(
            "/api/v1/jobs",
            files={"file": ("patient.jpg", b"\xff\xd8\xffimage", "image/jpeg")},
            headers=headers,
        )

    assert response.status_code == 202
    assert legacy.status_code == 202
    assert store.submission == (
        b"\xff\xd8\xffimage",
        "image/jpeg",
        "patient.jpg",
        "x" * 30,
        "upload-12345678",
    )


def test_compatibility_csv_neutralizes_spreadsheet_formulas() -> None:
    store = FakeStore()
    store.job["result"] = {"results": [{"raw_name": '=HYPERLINK("https://bad")'}]}
    with TestClient(create_app(store)) as client:
        response = client.get(f"/api/v1/jobs/{JOB_ID}/results.csv")

    assert response.status_code == 200
    assert "'=HYPERLINK" in response.text


def test_raw_image_api_rejects_mismatched_image_type() -> None:
    with TestClient(create_app(FakeStore())) as client:
        response = client.post(
            "/api/v1/jobs/image",
            content=b"not-png",
            headers={"Content-Type": "image/png", "X-Gemini-Api-Key": "x" * 30},
        )

    assert response.status_code == 400
    assert response.json() == {"error": "File content does not match its media type"}


def test_raw_image_stream_is_rejected_as_soon_as_size_limit_is_exceeded(monkeypatch) -> None:
    monkeypatch.setattr("labnorm.api.MAX_UPLOAD_BYTES", 5)
    with TestClient(create_app(FakeStore())) as client:
        response = client.post(
            "/api/v1/jobs/image",
            content=b"\xff\xd8\xff123",
            headers={"Content-Type": "image/jpeg", "X-Gemini-Api-Key": "x" * 30},
        )

    assert response.status_code == 413
    assert response.json() == {"error": "Image size must be between 1 byte and 13 MB"}


def test_api_always_requires_caller_key_even_when_environment_has_one(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "server-key-must-not-be-used")
    payload = {
        "raw_row_text": "Гемоглобин | 161",
        "raw_name": "Гемоглобин",
        "raw_value_text": "161",
    }
    with TestClient(create_app(FakeStore())) as client:
        response = client.post("/api/v1/jobs/ocr-row", json=payload)

    assert response.status_code == 401
    assert response.json() == {"error": "Set X-Gemini-Api-Key for this request"}


def test_api_accepts_structured_ocr_row() -> None:
    store = FakeStore()
    payload = {
        "raw_row_text": "Гемоглобин | 161 | г/л | 132-172",
        "raw_name": "Гемоглобин",
        "raw_value_text": "161",
        "raw_value": 161,
        "raw_unit": "г/л",
        "reference_low": 132,
        "reference_high": 172,
        "reference_text": "132-172",
        "sample_type": "Кровь (ЭДТА)",
    }
    with TestClient(create_app(store)) as client:
        response = client.post(
            "/api/v1/jobs/ocr-row",
            json=payload,
            headers={"X-Gemini-Api-Key": "x" * 30},
        )

    assert response.status_code == 202
    assert response.json()["input_type"] == "ocr_row"
    assert store.ocr_row_submission[0]["raw_name"] == "Гемоглобин"
    assert store.ocr_row_submission[0]["document_equipment"] == []
    assert store.ocr_row_submission[1] == "x" * 30


def test_api_rejects_oversized_ocr_fields() -> None:
    payload = {
        "raw_row_text": "x" * 10_001,
        "raw_name": "Hb",
        "raw_value_text": "1",
    }
    with TestClient(create_app(FakeStore())) as client:
        response = client.post(
            "/api/v1/jobs/ocr-row",
            json=payload,
            headers={"X-Gemini-Api-Key": "x" * 30},
        )

    assert response.status_code == 422


def test_api_rejects_oversized_ocr_body_before_json_parsing(monkeypatch) -> None:
    monkeypatch.setattr("labnorm.api.MAX_OCR_ROW_BYTES", 100)
    payload = b" " * 100 + b'{"raw_row_text":"x","raw_name":"Hb","raw_value_text":"1"}'
    with TestClient(create_app(FakeStore())) as client:
        response = client.post(
            "/api/v1/jobs/ocr-row",
            content=payload,
            headers={"Content-Type": "application/json", "X-Gemini-Api-Key": "x" * 30},
        )

    assert response.status_code == 413
    assert response.json() == {"error": "Structured OCR row must not exceed 64 KB"}


def test_api_rejects_non_json_ocr_content_type() -> None:
    payload = b'{"raw_row_text":"x","raw_name":"Hb","raw_value_text":"1"}'
    with TestClient(create_app(FakeStore())) as client:
        response = client.post(
            "/api/v1/jobs/ocr-row",
            content=payload,
            headers={"Content-Type": "text/plain", "X-Gemini-Api-Key": "x" * 30},
        )

    assert response.status_code == 415
    assert response.json() == {"error": "Structured OCR row must use JSON content type"}


def test_api_returns_retry_after_when_job_queue_is_full() -> None:
    class FullStore(FakeStore):
        def submit(self, *args, **kwargs):
            raise JobCapacityError("queue full")

    with TestClient(create_app(FullStore())) as client:
        response = client.post(
            "/api/v1/jobs/image",
            content=b"\xff\xd8\xffimage",
            headers={"Content-Type": "image/jpeg", "X-Gemini-Api-Key": "x" * 30},
        )

    assert response.status_code == 429
    assert response.headers["retry-after"] == "5"
    assert response.json() == {"error": "queue full"}


def test_cors_allows_frontend_submission_headers(monkeypatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "https://frontend.example")
    with TestClient(create_app(FakeStore())) as client:
        response = client.options(
            "/api/v1/jobs/image",
            headers={
                "Origin": "https://frontend.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": ("content-type,idempotency-key,x-gemini-api-key"),
            },
        )

    assert response.status_code == 200


def test_api_rejects_invalid_client_key_lengths() -> None:
    payload = {
        "raw_row_text": "Гемоглобин | 161",
        "raw_name": "Гемоглобин",
        "raw_value_text": "161",
    }
    with TestClient(create_app(FakeStore())) as client:
        for invalid_key in ("x" * 19, "x" * 501):
            response = client.post(
                "/api/v1/jobs/ocr-row",
                json=payload,
                headers={"X-Gemini-Api-Key": invalid_key},
            )
            assert response.status_code == 400
            assert response.json() == {"error": "Invalid Gemini API key length"}
