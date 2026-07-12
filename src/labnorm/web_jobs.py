from __future__ import annotations

import copy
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


class JobStore:
    def __init__(
        self,
        output_root: str | Path,
        *,
        fsli_path: str | Path,
        embedding_cache: str | Path,
        ocr_cache: str | Path,
    ):
        self.output_root = Path(output_root)
        self.fsli_path = Path(fsli_path)
        self.embedding_cache = Path(embedding_cache)
        self.ocr_cache = Path(ocr_cache)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self._jobs = self._load_jobs()
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="labnorm-web")

    def submit(
        self,
        image: bytes,
        suffix: str,
        filename: str,
        api_key: str | None = None,
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.output_root / job_id
        job_dir.mkdir(parents=True)
        image_path = job_dir / f"input{suffix}"
        image_path.write_bytes(image)
        self._create_job(job_id, filename, "image")

        def operation(progress: ProgressCallback) -> dict[str, Any]:
            return run_image_pipeline(
                image_path,
                job_dir,
                fsli_path=self.fsli_path,
                embedding_cache=self.embedding_cache,
                ocr_cache=self.ocr_cache,
                api_key=api_key,
                progress=progress,
            )

        self._executor.submit(self._run, job_id, operation)
        return job_id

    def submit_ocr_row(
        self,
        row: dict[str, Any],
        api_key: str | None = None,
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.output_root / job_id
        job_dir.mkdir(parents=True)
        self._create_job(job_id, "ocr-row.json", "ocr_row")

        def operation(progress: ProgressCallback) -> dict[str, Any]:
            return run_ocr_row_pipeline(
                row,
                job_dir,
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

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=False)

    def _run(
        self,
        job_id: str,
        operation: JobOperation,
    ) -> None:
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

    def _create_job(self, job_id: str, filename: str, input_type: str) -> None:
        now = time.time()
        with self._lock:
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
            self._persist(job_id)

    def _update(self, job_id: str, **values: Any) -> None:
        with self._lock:
            self._jobs[job_id].update(values)
            self._jobs[job_id]["updated_at"] = time.time()
            self._persist(job_id)

    def _load_jobs(self) -> dict[str, dict[str, Any]]:
        jobs: dict[str, dict[str, Any]] = {}
        for path in self.output_root.glob("*/job.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            job_id = str(job.get("id") or "")
            if job_id != path.parent.name:
                continue
            if job.get("status") in {"queued", "running"}:
                job.update(
                    status="failed",
                    stage="failed",
                    message="Processing was interrupted by a server restart",
                    error="Server restarted before the job completed",
                    updated_at=time.time(),
                )
                path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
            jobs[job_id] = job
        return jobs

    def _persist(self, job_id: str) -> None:
        path = self.output_root / job_id / "job.json"
        path.write_text(json.dumps(self._jobs[job_id], ensure_ascii=False), encoding="utf-8")
