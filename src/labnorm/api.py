from __future__ import annotations

import csv
import io
import os
from contextlib import asynccontextmanager
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Header, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.security import APIKeyHeader
from pydantic import ValidationError
from .api_models import JobAccepted, JobStatus, OcrRowRequest
from .fsli import load_fsli, render_fsli_document
from .gemini_embeddings import embedding_cache_is_complete
from .web_jobs import IdempotencyConflictError, JobCapacityError, JobStore


MAX_UPLOAD_MIB = 13
MAX_UPLOAD_BYTES = MAX_UPLOAD_MIB * 1024 * 1024
MAX_MULTIPART_OVERHEAD = 64 * 1024
MAX_OCR_ROW_BYTES = 64 * 1024
IMAGE_SIZE_ERROR = f"Image size must be between 1 byte and {MAX_UPLOAD_MIB} MB"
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
    description="Google Gemini API key supplied by the caller for this job only.",
)


def build_job_store() -> JobStore:
    root = Path(os.getenv("LABNORM_ROOT", Path.cwd())).resolve()
    output_root = Path(os.getenv("LABNORM_OUTPUT_ROOT", root / "outputs"))
    fsli_path = Path(
        os.getenv(
            "FSLI_PATH",
            root / "external/fsli/1.2.643.5.1.13.13.11.1080_3.64.csv",
        )
    )
    embedding_cache = output_root / "gemini_embedding_2_cache"
    if os.getenv("LABNORM_REQUIRE_REFERENCE_CACHE", "").lower() in {"1", "true", "yes"}:
        documents = [render_fsli_document(record) for record in load_fsli(fsli_path)]
        if not embedding_cache_is_complete(documents, embedding_cache, "fsli_documents"):
            raise RuntimeError(
                "Packaged FSLI reference embedding cache is missing, incomplete, or stale"
            )
    return JobStore(
        fsli_path=fsli_path,
        embedding_cache=embedding_cache,
        max_pending_jobs=int(os.getenv("LABNORM_MAX_PENDING_JOBS", "8")),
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
        title="B3Med Lab Normalization API",
        summary="OCR and FSLI normalization for laboratory reports",
        description=(
            "Normalize either a report image or one already structured OCR row. "
            "Poll the job, persist its result in the browser, then acknowledge deletion."
        ),
        version="1.2.0",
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
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type", "Idempotency-Key", "X-Gemini-Api-Key"],
        )

    @app.middleware("http")
    async def prevent_api_caching(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["Pragma"] = "no-cache"
            response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": str(exc.detail)},
            headers=exc.headers,
        )

    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/ready", include_in_schema=False)
    def ready() -> dict[str, str]:
        return {"status": "ready"}

    @app.post(
        "/api/v1/jobs/image",
        status_code=202,
        response_model=JobAccepted,
        tags=["Normalization"],
        summary="Start report normalization",
        description=(
            "Send up to 13 MB of JPEG, PNG, or WebP bytes directly or as multipart field "
            "'file'. Use the returned status_url until status becomes completed or failed, "
            "then DELETE that URL after receipt."
        ),
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    mime_type: {"schema": {"type": "string", "format": "binary"}}
                    for mime_type in IMAGE_TYPES
                }
                | {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["file"],
                            "properties": {
                                "file": {"type": "string", "format": "binary"},
                            },
                        }
                    }
                },
            }
        },
    )
    async def create_image_job(
        request: Request,
        api_key: Annotated[str | None, Security(gemini_key)] = None,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> JobAccepted:
        caller_key = _validate_api_key(api_key)
        content, mime_type, filename = await _read_image_request(request)
        job_id = _submit_image(
            request,
            content,
            mime_type,
            filename,
            caller_key,
            _validate_idempotency_key(idempotency_key),
        )
        return _accepted_job(job_id, "image")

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
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {"schema": OcrRowRequest.model_json_schema()},
                },
            }
        },
    )
    async def create_ocr_row_job(
        request: Request,
        api_key: Annotated[str | None, Security(gemini_key)] = None,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> JobAccepted:
        caller_key = _validate_api_key(api_key)
        _validate_json_content_type(request.headers.get("content-type"))
        body = await _read_limited_body(
            request,
            MAX_OCR_ROW_BYTES,
            "Structured OCR row must not exceed 64 KB",
        )
        try:
            row = OcrRowRequest.model_validate_json(body)
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from exc
        try:
            job_id = request.app.state.store.submit_ocr_row(
                row.model_dump(),
                caller_key,
                _validate_idempotency_key(idempotency_key),
            )
        except (JobCapacityError, IdempotencyConflictError) as exc:
            _raise_submission_error(exc)
        return _accepted_job(job_id, "ocr_row")

    @app.post("/api/v1/jobs", status_code=202, include_in_schema=False)
    async def legacy_create_image_job(
        request: Request,
        api_key: Annotated[str | None, Security(gemini_key)] = None,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> JobAccepted:
        content, mime_type, filename = await _read_image_request(request)
        job_id = _submit_image(
            request,
            content,
            mime_type,
            filename,
            _validate_api_key(api_key),
            _validate_idempotency_key(idempotency_key),
        )
        return _accepted_job(job_id, "image")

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
        rows = _result_rows(_find_job(request, job_id))
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {field: _safe_csv_value(value) for field, value in row.items()} for row in rows
        )
        body = ("\ufeff" + buffer.getvalue()).encode("utf-8")
        return Response(
            content=body,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="labnorm-{job_id}.csv"'},
        )

    @app.delete(
        "/api/v1/jobs/{job_id}",
        status_code=204,
        tags=["Normalization"],
        summary="Acknowledge and delete a terminal job",
    )
    def acknowledge_job(request: Request, job_id: str) -> Response:
        _validate_job_id(job_id)
        try:
            deleted = request.app.state.store.acknowledge(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Job not found")
        return Response(status_code=204)

    return app


def _accepted_job(job_id: str, input_type: str) -> JobAccepted:
    return JobAccepted(
        job_id=job_id,
        input_type=input_type,
        status_url=f"/api/v1/jobs/{job_id}",
        csv_url=f"/api/v1/jobs/{job_id}/results.csv",
    )


async def _read_image_request(request: Request) -> tuple[bytes, str, str]:
    content_type = request.headers.get("content-type") or ""
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type == "multipart/form-data":
        body = await _read_limited_body(
            request,
            MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD,
            IMAGE_SIZE_ERROR,
        )
        content, mime_type, filename = _parse_multipart_image(body, content_type)
    else:
        content = await _read_limited_body(
            request,
            MAX_UPLOAD_BYTES,
            IMAGE_SIZE_ERROR,
        )
        mime_type = media_type
        filename = ""
    suffix = _validate_image(content, mime_type)
    return content, mime_type, Path(filename or f"report{suffix}").name


async def _read_limited_body(request: Request, limit: int, detail: str) -> bytes:
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > limit:
            raise HTTPException(
                status_code=413,
                detail=detail,
            )
        content.extend(chunk)
    return bytes(content)


def _parse_multipart_image(body: bytes, content_type: str) -> tuple[bytes, str, str]:
    try:
        headers = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii")
    except UnicodeEncodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid multipart content type") from exc
    message = BytesParser(policy=policy.default).parsebytes(headers + body)
    if not message.is_multipart():
        raise HTTPException(status_code=400, detail="Invalid multipart image upload")
    for part in message.iter_parts():
        if part.get_param("name", header="content-disposition") != "file":
            continue
        content = part.get_payload(decode=True) or b""
        return content, part.get_content_type(), part.get_filename() or ""
    raise HTTPException(status_code=400, detail="Multipart field 'file' is required")


def _submit_image(
    request: Request,
    content: bytes,
    mime_type: str,
    filename: str,
    api_key: str,
    idempotency_key: str | None,
) -> str:
    try:
        return request.app.state.store.submit(
            content,
            mime_type,
            filename,
            api_key,
            idempotency_key,
        )
    except (JobCapacityError, IdempotencyConflictError) as exc:
        _raise_submission_error(exc)


def _validate_api_key(value: str | None) -> str:
    api_key = (value or "").strip()
    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="Set X-Gemini-Api-Key for this request",
        )
    if not 20 <= len(api_key) <= 500:
        raise HTTPException(status_code=400, detail="Invalid Gemini API key length")
    return api_key


def _validate_json_content_type(value: str | None) -> None:
    media_type = (value or "").split(";", 1)[0].strip().lower()
    if media_type != "application/json" and not media_type.endswith("+json"):
        raise HTTPException(status_code=415, detail="Structured OCR row must use JSON content type")


def _validate_idempotency_key(value: str | None) -> str | None:
    key = (value or "").strip()
    if not key:
        return None
    if not 8 <= len(key) <= 128 or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:-"
        for char in key
    ):
        raise HTTPException(status_code=400, detail="Invalid Idempotency-Key")
    return key


def _raise_submission_error(exc: Exception) -> None:
    if isinstance(exc, JobCapacityError):
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": "5"},
        ) from exc
    raise HTTPException(status_code=409, detail=str(exc)) from exc


def _validate_image(content: bytes, mime_type: str | None) -> str:
    if mime_type not in IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="Only JPEG, PNG, and WebP are supported")
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=IMAGE_SIZE_ERROR)
    suffix, validator = IMAGE_TYPES[mime_type]
    if not validator(content):
        raise HTTPException(status_code=400, detail="File content does not match its media type")
    return suffix


def _find_job(request: Request, job_id: str) -> dict[str, Any]:
    _validate_job_id(job_id)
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


def _safe_csv_value(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    return f"'{text}" if text.lstrip().startswith(("=", "+", "-", "@")) else text


def _validate_job_id(job_id: str) -> None:
    if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
        raise HTTPException(status_code=404, detail="Job not found")


app = create_app()
