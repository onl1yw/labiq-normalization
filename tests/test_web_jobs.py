import time

from labnorm.web_jobs import JobStore


def test_job_api_key_is_forwarded_but_not_exposed(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_pipeline(*args, **kwargs):
        captured["api_key"] = kwargs["api_key"]
        return {"results": [], "stats": {}, "document": {}}

    monkeypatch.setattr("labnorm.web_jobs.run_image_pipeline", fake_pipeline)
    store = JobStore(
        tmp_path / "jobs",
        fsli_path=tmp_path / "fsli.csv",
        embedding_cache=tmp_path / "embedding",
        ocr_cache=tmp_path / "ocr",
    )
    job_id = store.submit(b"image", ".jpg", "report.jpg", "private-job-key")

    for _ in range(100):
        job = store.get(job_id)
        if job and job["status"] == "completed":
            break
        time.sleep(0.01)
    store.close()

    assert captured["api_key"] == "private-job-key"
    assert "private-job-key" not in repr(job)


def test_completed_job_is_loaded_after_restart(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "labnorm.web_jobs.run_image_pipeline",
        lambda *args, **kwargs: {"results": [{"raw_name": "Hb"}], "stats": {}},
    )
    paths = {
        "output_root": tmp_path / "jobs",
        "fsli_path": tmp_path / "fsli.csv",
        "embedding_cache": tmp_path / "embedding",
        "ocr_cache": tmp_path / "ocr",
    }
    first = JobStore(**paths)
    job_id = first.submit(b"image", ".jpg", "report.jpg")
    for _ in range(100):
        if first.get(job_id)["status"] == "completed":
            break
        time.sleep(0.01)
    first.close()

    second = JobStore(**paths)
    restored = second.get(job_id)
    second.close()

    assert restored["status"] == "completed"
    assert restored["result"]["results"][0]["raw_name"] == "Hb"


def test_ocr_row_job_skips_image_pipeline_and_keeps_key_private(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_row_pipeline(row, *args, **kwargs):
        captured["row"] = row
        captured["api_key"] = kwargs["api_key"]
        return {"results": [{"raw_name": row["raw_name"]}], "stats": {}}

    monkeypatch.setattr("labnorm.web_jobs.run_ocr_row_pipeline", fake_row_pipeline)
    store = JobStore(
        tmp_path / "jobs",
        fsli_path=tmp_path / "fsli.csv",
        embedding_cache=tmp_path / "embedding",
        ocr_cache=tmp_path / "ocr",
    )
    job_id = store.submit_ocr_row({"raw_name": "Гемоглобин"}, "private-row-key")
    for _ in range(100):
        job = store.get(job_id)
        if job and job["status"] == "completed":
            break
        time.sleep(0.01)
    store.close()

    assert job["input_type"] == "ocr_row"
    assert captured["row"] == {"raw_name": "Гемоглобин"}
    assert captured["api_key"] == "private-row-key"
    assert "private-row-key" not in repr(job)
