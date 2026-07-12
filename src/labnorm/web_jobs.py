from __future__ import annotations

import copy
import hashlib
import json
import time
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any

from .app_pipeline import run_image_pipeline
from .ocr_row_pipeline import run_ocr_row_pipeline


ProgressCallback = Callable[[str, str, float], None]
JobOperation = Callable[[ProgressCallback], dict[str, Any]]
TERMINAL_STATUSES = {"completed", "failed"}


class JobCapacityError(RuntimeError):
    """Raised when the in-memory worker queue cannot accept another job."""


class IdempotencyConflictError(RuntimeError):
    """Raised when one idempotency key is reused for a different payload."""


class JobStore:
    """Process web jobs without persisting user inputs or results to disk."""

    def __init__(
        self,
        *,
        fsli_path: str | Path,
        embedding_cache: str | Path,
        max_completed_unclaimed: int = 100,
        max_pending_jobs: int = 8,
    ):
        if max_completed_unclaimed < 1:
            raise ValueError("max_completed_unclaimed must be positive")
        if max_pending_jobs < 1:
            raise ValueError("max_pending_jobs must be positive")
        self.fsli_path = Path(fsli_path)
        self.embedding_cache = Path(embedding_cache)
        self.max_completed_unclaimed = max_completed_unclaimed
        self.max_pending_jobs = max_pending_jobs
        self._jobs: dict[str, dict[str, Any]] = {}
        self._idempotency: dict[tuple[str, str], tuple[str, str]] = {}
        self._job_idempotency: dict[str, tuple[str, str]] = {}
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="labnorm-web")

    def submit(
        self,
        image: bytes,
        mime_type: str,
        filename: str,
        api_key: str,
        idempotency_key: str | None = None,
    ) -> str:
        fingerprint = hashlib.sha256(mime_type.encode("ascii") + b"\0" + image).hexdigest()
        job_id, created = self._reserve_job(
            filename,
            "image",
            idempotency_key=idempotency_key,
            fingerprint=fingerprint,
        )
        if not created:
            return job_id

        def operation(progress: ProgressCallback) -> dict[str, Any]:
            return run_image_pipeline(
                image,
                mime_type,
                fsli_path=self.fsli_path,
                embedding_cache=self.embedding_cache,
                api_key=api_key,
                progress=progress,
            )

        self._executor.submit(self._run, job_id, operation)
        return job_id

    def submit_ocr_row(
        self,
        row: dict[str, Any],
        api_key: str,
        idempotency_key: str | None = None,
    ) -> str:
        serialized = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        fingerprint = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        job_id, created = self._reserve_job(
            "ocr-row.json",
            "ocr_row",
            idempotency_key=idempotency_key,
            fingerprint=fingerprint,
        )
        if not created:
            return job_id

        def operation(progress: ProgressCallback) -> dict[str, Any]:
            return run_ocr_row_pipeline(
                row,
                fsli_path=self.fsli_path,
                embedding_cache=self.embedding_cache,
                api_key=api_key,
                progress=progress,
            )

        self._executor.submit(self._run, job_id, operation)
        return job_id

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            value = self._jobs.get(job_id)
            return copy.deepcopy(value) if value else None

    def acknowledge(self, job_id: str) -> bool:
        """Delete a terminal job after the browser has durably received its result."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job["status"] not in TERMINAL_STATUSES:
                raise RuntimeError("Job is still processing")
            del self._jobs[job_id]
            self._remove_idempotency_locked(job_id)
            return True

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run(self, job_id: str, operation: JobOperation) -> None:
        self._update(
            job_id,
            status="running",
            stage="starting",
            message="Запускаем обработку",
            progress=0.02,
        )
        try:
            result = operation(
                lambda stage, message, value: self._update(
                    job_id,
                    status="running",
                    stage=stage,
                    message=message,
                    progress=value,
                ),
            )
        except Exception as exc:  # noqa: BLE001 - boundary for background jobs
            traceback.print_exc()
            self._update(
                job_id,
                status="failed",
                stage="failed",
                message="Обработка завершилась с ошибкой",
                error=str(exc),
            )
            return
        self._update(
            job_id,
            status="completed",
            stage="done",
            message="Готово",
            progress=1.0,
            result=result,
        )

    def _reserve_job(
        self,
        filename: str,
        input_type: str,
        *,
        idempotency_key: str | None,
        fingerprint: str,
    ) -> tuple[str, bool]:
        now = time.time()
        with self._lock:
            key = (input_type, idempotency_key) if idempotency_key else None
            if key and key in self._idempotency:
                existing_id, existing_fingerprint = self._idempotency[key]
                if existing_fingerprint != fingerprint:
                    raise IdempotencyConflictError(
                        "Idempotency-Key was already used for a different request"
                    )
                if existing_id in self._jobs:
                    return existing_id, False
                del self._idempotency[key]
                self._job_idempotency.pop(existing_id, None)

            pending = sum(job["status"] not in TERMINAL_STATUSES for job in self._jobs.values())
            if pending >= self.max_pending_jobs:
                raise JobCapacityError("Too many jobs are queued or running; retry later")

            job_id = uuid.uuid4().hex
            self._jobs[job_id] = {
                "id": job_id,
                "filename": filename,
                "input_type": input_type,
                "status": "queued",
                "stage": "queued",
                "message": "Задание поставлено в очередь",
                "progress": 0.0,
                "created_at": now,
                "updated_at": now,
                "result": None,
                "error": None,
            }
            if key:
                self._idempotency[key] = (job_id, fingerprint)
                self._job_idempotency[job_id] = key
            return job_id, True

    def _update(self, job_id: str, **values: Any) -> None:
        with self._lock:
            self._jobs[job_id].update(values)
            self._jobs[job_id]["updated_at"] = time.time()
            self._prune_completed_locked()

    def _prune_completed_locked(self) -> None:
        completed = sorted(
            (job for job in self._jobs.values() if job["status"] in TERMINAL_STATUSES),
            key=lambda job: job["updated_at"],
        )
        for job in completed[: -self.max_completed_unclaimed]:
            del self._jobs[job["id"]]
            self._remove_idempotency_locked(job["id"])

    def _remove_idempotency_locked(self, job_id: str) -> None:
        key = self._job_idempotency.pop(job_id, None)
        if key:
            self._idempotency.pop(key, None)
