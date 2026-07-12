from __future__ import annotations

import http.client
import json
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import certifi

from .provider_auth import require_provider_api_key


RETRYABLE_HTTP_CODES = {408, 409, 425, 429, 500, 502, 503, 504}


class GoogleApiError(RuntimeError):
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


class GoogleGenerateContentTransport:
    def __init__(
        self,
        model: str,
        *,
        timeout: int = 300,
        min_request_interval: float = 25.0,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        api_key: str | None = None,
    ):
        self.endpoint = f"{base_url.rstrip('/')}/models/{model}:generateContent"
        self.api_key = require_provider_api_key(api_key)
        self.timeout = timeout
        self.min_request_interval = min_request_interval
        self.ssl_context = ssl.create_default_context(cafile=certifi.where())
        self.request_count = 0
        self._counter_lock = threading.Lock()
        self._rate_lock = threading.Lock()
        self._last_request_at = 0.0

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._wait_for_request_slot()
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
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
                body = json.loads(response.read().decode("utf-8"))
                with self._counter_lock:
                    self.request_count += 1
                if not isinstance(body, dict):
                    raise json.JSONDecodeError("Expected JSON object", "", 0)
                return body
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise GoogleApiError(
                f"Google generateContent HTTP {exc.code}: {detail[:1000]}",
                retryable=exc.code in RETRYABLE_HTTP_CODES,
                retry_after=retry_after_seconds(exc, detail),
            ) from exc
        except (
            urllib.error.URLError,
            TimeoutError,
            http.client.RemoteDisconnected,
            ConnectionResetError,
            ssl.SSLError,
        ) as exc:
            raise GoogleApiError(f"Google generateContent network error: {exc}", retryable=True) from exc

    def _wait_for_request_slot(self) -> None:
        with self._rate_lock:
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < self.min_request_interval:
                time.sleep(self.min_request_interval - elapsed)
            self._last_request_at = time.monotonic()


def retry_after_seconds(exc: urllib.error.HTTPError, detail: str) -> float | None:
    header = exc.headers.get("Retry-After") if exc.headers else None
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", detail, flags=re.IGNORECASE)
    return float(match.group(1)) if match else None
