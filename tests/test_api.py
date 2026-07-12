from fastapi.testclient import TestClient

from labnorm.api import create_app


class FakeStore:
    def __init__(self) -> None:
        self.submission = None
        self.ocr_row_submission = None
        self.job = {
            "id": "a4a7f312bb48",
            "filename": "report.jpg",
            "status": "completed",
            "stage": "done",
            "message": "Done",
            "progress": 1.0,
            "created_at": 1.0,
            "updated_at": 2.0,
            "result": {
                "results": [{"raw_name": "Hemoglobin", "raw_value": "161"}],
            },
            "error": None,
        }

    def submit(self, content, suffix, filename, api_key):
        self.submission = (content, suffix, filename, api_key)
        return self.job["id"]

    def submit_ocr_row(self, row, api_key):
        self.ocr_row_submission = (row, api_key)
        return self.job["id"]

    def get(self, job_id):
        return self.job if job_id == self.job["id"] else None


def test_public_api_upload_status_csv_and_docs() -> None:
    store = FakeStore()
    with TestClient(create_app(store)) as client:
        response = client.post(
            "/api/v1/jobs/image",
            files={"file": ("report.jpg", b"\xff\xd8\xffimage", "image/jpeg")},
            headers={"X-Gemini-Api-Key": "x" * 30},
        )

        assert response.status_code == 202
        assert response.json() == {
            "job_id": "a4a7f312bb48",
            "input_type": "image",
            "status": "queued",
            "status_url": "/api/v1/jobs/a4a7f312bb48",
            "csv_url": "/api/v1/jobs/a4a7f312bb48/results.csv",
        }
        assert store.submission == (b"\xff\xd8\xffimage", ".jpg", "report.jpg", "x" * 30)
        assert client.get(response.json()["status_url"]).json()["status"] == "completed"
        csv_response = client.get(response.json()["csv_url"])
        assert csv_response.status_code == 200
        assert "Hemoglobin,161" in csv_response.text
        assert client.get("/api/docs").status_code == 200
        openapi = client.get("/api/openapi.json").json()
        assert openapi["info"]["version"] == "0.1.0"
        assert "/api/v1/jobs/image" in openapi["paths"]
        assert "/api/v1/jobs/ocr-row" in openapi["paths"]
        assert client.get("/api/config").status_code == 404


def test_public_api_rejects_mismatched_image_type() -> None:
    with TestClient(create_app(FakeStore())) as client:
        response = client.post(
            "/api/v1/jobs/image",
            files={"file": ("report.png", b"not-png", "image/png")},
            headers={"X-Gemini-Api-Key": "x" * 30},
        )

    assert response.status_code == 400
    assert response.json() == {"error": "File content does not match its media type"}


def test_public_api_accepts_structured_ocr_row() -> None:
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


def test_public_api_rejects_invalid_client_key_lengths() -> None:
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
