from __future__ import annotations

import base64
import http.client
import json
import mimetypes
import random
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import certifi

from .extraction_schema import EXTRACTION_PROMPT, LAB_REPORT_SCHEMA, payload_shape_issues
from .provider_auth import require_provider_api_key


RETRYABLE_HTTP_CODES = {408, 409, 425, 429, 500, 502, 503, 504}


class GeminiVisionError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


@dataclass(frozen=True)
class GeminiVisionResponse:
    extraction: dict[str, Any]
    response_id: str
    provider: str
    usage: dict[str, Any]
    input_image_count: int
    finish_reason: str
    response_warnings: tuple[str, ...]


class GeminiVisionClient:
    def __init__(
        self,
        model: str = "gemma-4-26b-a4b-it",
        thinking_level: str | None = None,
        timeout: int = 600,
        max_retries: int = 5,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        api_key: str | None = None,
        stream: bool = True,
    ):
        if thinking_level not in {None, "low", "high"}:
            raise ValueError("thinking_level must be low, high, or None for model default.")
        self.model = model
        self.thinking_level = thinking_level
        self.timeout = timeout
        self.max_retries = max_retries
        self.base_url = base_url.rstrip("/")
        self.api_key = require_provider_api_key(api_key)
        self.stream = stream
        self.ssl_context = ssl.create_default_context(cafile=certifi.where())

    def extract(self, image_path: str | Path) -> GeminiVisionResponse:
        payload = self._build_payload(Path(image_path))
        return self._extract_payload(payload)

    def extract_bytes(self, image: bytes, mime_type: str) -> GeminiVisionResponse:
        if not image:
            raise ValueError("image must not be empty")
        if not mime_type.startswith("image/"):
            raise ValueError("mime_type must be an image media type")
        return self._extract_payload(self._build_payload_bytes(image, mime_type))

    def _extract_payload(self, payload: dict[str, Any]) -> GeminiVisionResponse:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._parse_response(self._request(payload))
            except GeminiVisionError as exc:
                last_error = exc
                retryable = exc.retryable
                retry_after = exc.retry_after
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                last_error = GeminiVisionError(f"Malformed Gemini response: {exc}", retryable=True)
                retryable = True
                retry_after = None
            if attempt >= self.max_retries or not retryable:
                raise last_error
            delay = retry_after if retry_after is not None else min(30.0, 2**attempt)
            time.sleep(delay + random.uniform(0.0, 0.5))
        raise GeminiVisionError(f"Gemini request failed: {last_error}")

    def _build_payload(self, image_path: Path) -> dict[str, Any]:
        mime_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
        return self._build_payload_bytes(image_path.read_bytes(), mime_type)

    def _build_payload_bytes(self, image: bytes, mime_type: str) -> dict[str, Any]:
        encoded = base64.b64encode(image).decode("ascii")
        generation_config: dict[str, Any] = {
            "temperature": 0,
            "seed": 42,
            "max_output_tokens": 32768,
            "response_mime_type": "application/json",
            "response_json_schema": LAB_REPORT_SCHEMA,
        }
        if self.thinking_level is not None:
            generation_config["thinking_config"] = {"thinking_level": self.thinking_level}
        return {
            "system_instruction": {
                "parts": [{"text": "You are a precise medical document transcription engine."}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": mime_type, "data": encoded}},
                        {"text": EXTRACTION_PROMPT},
                    ],
                }
            ],
            "generation_config": generation_config,
        }

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        method = "streamGenerateContent?alt=sse" if self.stream else "generateContent"
        request = urllib.request.Request(
            f"{self.base_url}/models/{self.model}:{method}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "labiq-normalization/0.2",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout, context=self.ssl_context
            ) as response:
                body = (
                    _read_stream_response(response)
                    if self.stream
                    else json.loads(response.read().decode("utf-8"))
                )
                if not isinstance(body, dict):
                    raise json.JSONDecodeError("Expected JSON object", "", 0)
                return body
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise GeminiVisionError(
                f"Gemini HTTP {exc.code}: {detail[:1000]}",
                retryable=exc.code in RETRYABLE_HTTP_CODES,
                retry_after=_retry_after(exc.headers.get("Retry-After")),
            ) from exc
        except (
            urllib.error.URLError,
            TimeoutError,
            http.client.RemoteDisconnected,
            ConnectionResetError,
            ssl.SSLError,
        ) as exc:
            raise GeminiVisionError(f"Gemini network error: {exc}", retryable=True) from exc

    def _parse_response(self, body: dict[str, Any]) -> GeminiVisionResponse:
        candidate = (body.get("candidates") or [{}])[0]
        finish_reason = str(candidate.get("finishReason") or candidate.get("finish_reason") or "")
        if finish_reason != "STOP":
            raise GeminiVisionError(
                f"Gemini generation ended with reason={finish_reason or 'missing'}: "
                f"{_safe_excerpt(body)}",
                retryable=finish_reason in {"OTHER", "UNSPECIFIED"},
            )
        extraction, response_warnings = _best_extraction(body)
        return GeminiVisionResponse(
            extraction=extraction,
            response_id=str(body.get("responseId") or body.get("response_id") or ""),
            provider="google-ai-studio-direct-generate-content",
            usage=_normalize_usage(body.get("usageMetadata") or body.get("usage_metadata")),
            input_image_count=1,
            finish_reason=finish_reason,
            response_warnings=response_warnings,
        )


def _model_texts(body: dict[str, Any]) -> list[str]:
    candidates = body.get("candidates") or []
    if candidates:
        content = candidates[0].get("content") or {}
        parts = [part["text"] for part in content.get("parts") or [] if "text" in part]
        if parts:
            return [*parts, "".join(parts)] if len(parts) > 1 else parts
    raise json.JSONDecodeError("Gemini response contained no model text", "", 0)


def _read_stream_response(response: Any) -> dict[str, Any]:
    chunks = []
    for raw_line in response:
        line = raw_line.decode("utf-8").strip()
        if line.startswith("data:"):
            chunks.append(json.loads(line.removeprefix("data:").strip()))
    if not chunks:
        raise json.JSONDecodeError("Gemini stream contained no chunks", "", 0)
    return _merge_stream_chunks(chunks)


def _merge_stream_chunks(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    texts = []
    finish_reason = ""
    usage: dict[str, Any] = {}
    response_id = ""
    for chunk in chunks:
        response_id = str(chunk.get("responseId") or response_id)
        usage = chunk.get("usageMetadata") or usage
        candidates = chunk.get("candidates") or []
        if not candidates:
            continue
        candidate = candidates[0]
        finish_reason = str(candidate.get("finishReason") or finish_reason)
        parts = (candidate.get("content") or {}).get("parts") or []
        texts.extend(str(part["text"]) for part in parts if "text" in part)
    return {
        "responseId": response_id,
        "candidates": [
            {
                "finishReason": finish_reason,
                "content": {"parts": [{"text": "".join(texts)}]},
            }
        ],
        "usageMetadata": usage,
    }


def _best_extraction(body: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    valid: list[dict[str, Any]] = []
    shape_errors: list[str] = []
    for content in _model_texts(body):
        try:
            objects = _parse_json_objects(content)
        except json.JSONDecodeError:
            continue
        for candidate in objects:
            issues = payload_shape_issues(candidate)
            if issues:
                shape_errors.extend(issues)
            else:
                valid.append(candidate)
    if not valid:
        detail = ",".join(sorted(set(shape_errors))) or "no valid JSON object"
        raise GeminiVisionError(f"Gemini extraction schema mismatch: {detail}", retryable=True)
    unique = {json.dumps(item, ensure_ascii=False, sort_keys=True) for item in valid}
    warnings = ("multiple_valid_json_objects_returned",) if len(unique) > 1 else ()
    return max(valid, key=lambda item: len(item.get("results") or [])), warnings


def _parse_json_objects(content: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    position = 0
    objects: list[dict[str, Any]] = []
    while position < len(content):
        while position < len(content) and content[position].isspace():
            position += 1
        if position >= len(content):
            break
        parsed, position = decoder.raw_decode(content, position)
        if not isinstance(parsed, dict):
            raise json.JSONDecodeError("Expected JSON object", content, position)
        objects.append(parsed)
    if not objects:
        raise json.JSONDecodeError("Expected at least one JSON object", content, 0)
    return objects


def _normalize_usage(raw_usage: Any) -> dict[str, Any]:
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    return {
        "prompt_tokens": usage.get("promptTokenCount") or usage.get("prompt_token_count"),
        "completion_tokens": usage.get("candidatesTokenCount")
        or usage.get("candidates_token_count"),
        "reasoning_tokens": usage.get("thoughtsTokenCount")
        or usage.get("thoughts_token_count")
        or 0,
        "total_tokens": usage.get("totalTokenCount") or usage.get("total_token_count"),
        "input_tokens_by_modality": usage.get("promptTokensDetails")
        or usage.get("prompt_tokens_details")
        or [],
    }


def _retry_after(value: str | None) -> float | None:
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


def _safe_excerpt(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)[:1000]
