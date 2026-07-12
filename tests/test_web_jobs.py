import time

import pytest

from labnorm.web_jobs import IdempotencyConflictError, JobCapacityError, JobStore


def _store(tmp_path, **kwargs) -> JobStore:
    return JobStore(
        fsli_path=tmp_path / "fsli.csv",
        embedding_cache=tmp_path / "embedding",
        **kwargs,
    )


def _wait(store: JobStore, job_id: str):
    for _ in range(100):
        job = store.get(job_id)
        if job and job["status"] in {"completed", "failed"}:
            return job
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_image_and_key_are_forwarded_but_never_persisted(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_pipeline(image, mime_type, **kwargs):
        captured.update(image=image, mime_type=mime_type, api_key=kwargs["api_key"])
        return {"results": [], "stats": {}, "document": {}}

    monkeypatch.setattr("labnorm.web_jobs.run_image_pipeline", fake_pipeline)
    store = _store(tmp_path)
    job_id = store.submit(b"image", "image/jpeg", "report.jpg", "private-job-key")
    job = _wait(store, job_id)
    store.close()

    assert captured == {
        "image": b"image",
        "mime_type": "image/jpeg",
        "api_key": "private-job-key",
    }
    assert "private-job-key" not in repr(job)
    assert "b'image'" not in repr(job)
    assert not (tmp_path / "jobs").exists()


def test_terminal_job_is_deleted_only_after_acknowledgement(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "labnorm.web_jobs.run_image_pipeline",
        lambda *args, **kwargs: {"results": [{"raw_name": "Hb"}], "stats": {}},
    )
    store = _store(tmp_path)
    job_id = store.submit(b"image", "image/jpeg", "report.jpg", "private-job-key")
    assert _wait(store, job_id)["result"]["results"][0]["raw_name"] == "Hb"

    assert store.acknowledge(job_id) is True
    assert store.get(job_id) is None
    assert store.acknowledge(job_id) is False
    store.close()


def test_running_job_cannot_be_acknowledged(monkeypatch, tmp_path) -> None:
    release = False

    def slow_pipeline(*args, **kwargs):
        nonlocal release
        while not release:
            time.sleep(0.001)
        return {"results": [], "stats": {}}

    monkeypatch.setattr("labnorm.web_jobs.run_image_pipeline", slow_pipeline)
    store = _store(tmp_path)
    job_id = store.submit(b"image", "image/jpeg", "report.jpg", "private-job-key")
    for _ in range(100):
        if store.get(job_id)["status"] == "running":
            break
        time.sleep(0.001)
    with pytest.raises(RuntimeError, match="still processing"):
        store.acknowledge(job_id)
    release = True
    _wait(store, job_id)
    store.close()


def test_oldest_unclaimed_terminal_job_is_pruned(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "labnorm.web_jobs.run_ocr_row_pipeline",
        lambda row, **kwargs: {"results": [{"raw_name": row["raw_name"]}], "stats": {}},
    )
    store = _store(tmp_path, max_completed_unclaimed=1)
    first = store.submit_ocr_row({"raw_name": "Hb"}, "private-row-key")
    _wait(store, first)
    second = store.submit_ocr_row({"raw_name": "WBC"}, "private-row-key")
    _wait(store, second)

    assert store.get(first) is None
    assert store.get(second)["result"]["results"][0]["raw_name"] == "WBC"
    store.close()


def test_pending_job_limit_rejects_before_image_is_queued(monkeypatch, tmp_path) -> None:
    release = False

    def slow_pipeline(*args, **kwargs):
        nonlocal release
        while not release:
            time.sleep(0.001)
        return {"results": [], "stats": {}}

    monkeypatch.setattr("labnorm.web_jobs.run_image_pipeline", slow_pipeline)
    store = _store(tmp_path, max_pending_jobs=1)
    first = store.submit(b"first", "image/jpeg", "first.jpg", "private-job-key")

    with pytest.raises(JobCapacityError, match="Too many jobs"):
        store.submit(b"second", "image/jpeg", "second.jpg", "private-job-key")

    release = True
    _wait(store, first)
    store.close()


def test_idempotency_key_reuses_job_and_rejects_different_payload(monkeypatch, tmp_path) -> None:
    calls = 0

    def fake_pipeline(*args, **kwargs):
        nonlocal calls
        calls += 1
        return {"results": [], "stats": {}}

    monkeypatch.setattr("labnorm.web_jobs.run_image_pipeline", fake_pipeline)
    store = _store(tmp_path)
    first = store.submit(
        b"image",
        "image/jpeg",
        "report.jpg",
        "private-job-key",
        "submission-12345678",
    )
    repeated = store.submit(
        b"image",
        "image/jpeg",
        "report.jpg",
        "private-job-key",
        "submission-12345678",
    )

    with pytest.raises(IdempotencyConflictError, match="different request"):
        store.submit(
            b"other-image",
            "image/jpeg",
            "report.jpg",
            "private-job-key",
            "submission-12345678",
        )

    _wait(store, first)
    store.close()
    assert repeated == first
    assert calls == 1


def test_shutdown_cancels_jobs_that_have_not_started(monkeypatch, tmp_path) -> None:
    release = False
    processed = []

    def controlled_pipeline(image, *args, **kwargs):
        nonlocal release
        processed.append(image)
        while image == b"first" and not release:
            time.sleep(0.001)
        return {"results": [], "stats": {}}

    monkeypatch.setattr("labnorm.web_jobs.run_image_pipeline", controlled_pipeline)
    store = _store(tmp_path)
    first = store.submit(b"first", "image/jpeg", "first.jpg", "private-job-key")
    second = store.submit(b"second", "image/jpeg", "second.jpg", "private-job-key")
    for _ in range(100):
        if store.get(first)["status"] == "running":
            break
        time.sleep(0.001)

    store.close()
    release = True
    _wait(store, first)
    time.sleep(0.01)

    assert processed == [b"first"]
    assert store.get(second)["status"] == "queued"
