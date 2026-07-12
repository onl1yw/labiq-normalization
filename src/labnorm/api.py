from __future__ import annotations

import csv
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Request, Security, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.security import APIKeyHeader
from .api_models import JobAccepted, JobStatus, OcrRowRequest
from .env import api_key_configured
from .web_jobs import JobStore


MAX_UPLOAD_BYTES = 20 * 1024 * 1024
IMAGE_TYPES = {
    "image/jpeg": (".jpg", lambda value: value.startswith(b"\xff\xd8\xff")),
    "image/png": (".png", lambda value: value.startswith(b"\x89PNG\r\n\x1a\n")),
    "image/webp": (
        ".webp",
        lambda value: len(value) > 12 and value[:4] == b"RIFF" and value[8:12] == b"WEBP",
    ),
}


gemini_key = APIKeyHeader(
    name="X-Gemini-Api-Key",
    scheme_name="GeminiApiKey",
    auto_error=False,
    description="Google Gemini API key. Optional when the server has GEMINI_API_KEY.",
)


def build_job_store() -> JobStore:
    root = Path(os.getenv("LABNORM_ROOT", Path.cwd())).resolve()
    output_root = Path(os.getenv("LABNORM_OUTPUT_ROOT", root / "outputs"))
    return JobStore(
        output_root / "web_jobs",
        fsli_path=os.getenv(
            "FSLI_PATH",
            root / "external/fsli/1.2.643.5.1.13.13.11.1080_3.64.csv",
        ),
        embedding_cache=output_root / "gemini_embedding_2_cache",
        ocr_cache=output_root / "web_cache/ocr",
    )


def create_app(store: JobStore | None = None) -> FastAPI:
    owns_store = store is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = store or build_job_store()
        yield
        if owns_store:
            app.state.store.close()

    app = FastAPI(
        title="LABIQ Normalization API",
        summary="OCR and FSLI normalization for laboratory reports",
        description=(
            "Normalize either a report image or one already structured OCR row. "
            "Poll the job, then read normalized JSON or download CSV."
        ),
        version="0.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
        lifespan=lifespan,
    )
    origins = [value.strip() for value in os.getenv("CORS_ORIGINS", "").split(",") if value]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-Gemini-Api-Key"],
        )

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})

    @app.get("/healthz", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/api/v1/jobs/image",
        status_code=202,
        response_model=JobAccepted,
        tags=["Normalization"],
        summary="Start report normalization",
        description=(
            "Send one report image as multipart/form-data. Use the returned status_url "
            "until status becomes completed or failed."
        ),
    )
    async def create_image_job(
        request: Request,
        file: Annotated[
            UploadFile,
            File(description="Laboratory report image, up to 20 MB"),
        ],
        api_key: Annotated[str | None, Security(gemini_key)] = None,
    ) -> JobAccepted:
        return await _submit_image(
            request,
            file,
            _validate_api_key(api_key),
        )

    @app.post(
        "/api/v1/jobs/ocr-row",
        status_code=202,
        response_model=JobAccepted,
        tags=["Normalization"],
        summary="Normalize one structured OCR row",
        description=(
            "Skip image OCR and run the supplied fields through the same FSLI embedding "
            "retrieval and Gemini matcher used for image jobs."
        ),
    )
    def create_ocr_row_job(
        request: Request,
        row: OcrRowRequest,
        api_key: Annotated[str | None, Security(gemini_key)] = None,
    ) -> JobAccepted:
        job_id = request.app.state.store.submit_ocr_row(
            row.model_dump(),
            _validate_api_key(api_key),
        )
        return _accepted_job(job_id, "ocr_row")

    @app.post("/api/v1/jobs", status_code=202, include_in_schema=False)
    async def legacy_create_image_job(
        request: Request,
        file: Annotated[UploadFile, File()],
        api_key: Annotated[str | None, Security(gemini_key)] = None,
    ) -> JobAccepted:
        return await _submit_image(request, file, _validate_api_key(api_key))

    @app.get(
        "/api/v1/jobs/{job_id}",
        response_model=JobStatus,
        tags=["Normalization"],
        summary="Get job status and result",
    )
    def get_job(request: Request, job_id: str) -> dict[str, Any]:
        job = _find_job(request, job_id)
        return job

    @app.get(
        "/api/v1/jobs/{job_id}/results.csv",
        tags=["Normalization"],
        summary="Download normalized rows as CSV",
        response_class=Response,
    )
    def get_csv(request: Request, job_id: str) -> Response:
        job = _find_job(request, job_id)
        rows = _result_rows(job)
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        body = ("\ufeff" + buffer.getvalue()).encode("utf-8")
        return Response(
            content=body,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="labnorm-{job_id}.csv"'
            },
        )

    return app


async def _submit_image(
    request: Request,
    file: UploadFile,
    api_key: str | None,
) -> JobAccepted:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    suffix = _validate_image(content, file.content_type)
    filename = Path(file.filename or f"report{suffix}").name
    job_id = request.app.state.store.submit(content, suffix, filename, api_key)
    return _accepted_job(job_id, "image")


def _accepted_job(job_id: str, input_type: str) -> JobAccepted:
    return JobAccepted(
        job_id=job_id,
        input_type=input_type,
        status_url=f"/api/v1/jobs/{job_id}",
        csv_url=f"/api/v1/jobs/{job_id}/results.csv",
    )


def _validate_api_key(value: str | None) -> str | None:
    api_key = (value or "").strip()
    if api_key and not 20 <= len(api_key) <= 500:
        raise HTTPException(status_code=400, detail="Invalid Gemini API key length")
    if not api_key and not api_key_configured("GEMINI_API_KEY"):
        raise HTTPException(
            status_code=401,
            detail="Set X-Gemini-Api-Key or configure GEMINI_API_KEY on the server",
        )
    return api_key or None


def _validate_image(content: bytes, mime_type: str | None) -> str:
    if mime_type not in IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="Only JPEG, PNG, and WebP are supported")
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image size must be between 1 byte and 20 MB")
    suffix, validator = IMAGE_TYPES[mime_type]
    if not validator(content):
        raise HTTPException(status_code=400, detail="File content does not match its media type")
    return suffix


def _find_job(request: Request, job_id: str) -> dict[str, Any]:
    if len(job_id) != 12 or any(char not in "0123456789abcdef" for char in job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    job = request.app.state.store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def _result_rows(job: dict[str, Any]) -> list[dict[str, Any]]:
    result = job.get("result")
    rows = result.get("results") if isinstance(result, dict) else None
    if not isinstance(rows, list) or not rows:
        raise HTTPException(status_code=409, detail="Result is not ready")
    return rows


app = create_app()
