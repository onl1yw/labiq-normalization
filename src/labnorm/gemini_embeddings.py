from __future__ import annotations

import hashlib
import json
import random
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import certifi
import numpy as np
from numpy.typing import NDArray

from .provider_auth import require_provider_api_key


FloatMatrix = NDArray[np.float32]
ProgressCallback = Callable[[int, int], None]
RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}


def embedding_cache_is_complete(
    texts: Sequence[str],
    cache_dir: str | Path,
    cache_name: str,
    *,
    model: str = "gemini-embedding-2",
    dimension: int = 3072,
) -> bool:
    cache_root = Path(cache_dir)
    vectors_path = cache_root / f"{cache_name}.npy"
    done_path = cache_root / f"{cache_name}.done.npy"
    metadata_path = cache_root / f"{cache_name}.json"
    expected = _embedding_metadata(texts, model=model, dimension=dimension)
    if not GeminiEmbeddingClient._cache_matches(metadata_path, vectors_path, done_path, expected):
        return False
    try:
        done = np.load(done_path, mmap_mode="r")
        return bool(done.all())
    except (OSError, ValueError):
        return False


def _embedding_metadata(texts: Sequence[str], *, model: str, dimension: int) -> dict[str, Any]:
    digest = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return {
        "schema_version": 1,
        "model": model,
        "dimension": dimension,
        "count": len(texts),
        "texts_sha256": digest.hexdigest(),
    }


class GeminiEmbeddingClient:
    name = "google"

    def __init__(
        self,
        model: str = "gemini-embedding-2",
        dimension: int = 3072,
        batch_size: int = 100,
        timeout_seconds: int = 180,
        max_retries: int = 7,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        api_key: str | None = None,
    ):
        self.model = model
        self.dimension = dimension
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.api_key = require_provider_api_key(api_key)
        self.endpoint = f"{base_url.rstrip('/')}/models/{model}:batchEmbedContents"
        self.ssl_context = ssl.create_default_context(cafile=certifi.where())
        self.request_count = 0
        self.prompt_tokens = 0

    def embed_cached(
        self,
        texts: Sequence[str],
        cache_dir: str | Path,
        cache_name: str,
        progress: ProgressCallback | None = None,
    ) -> FloatMatrix:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        vectors_path = cache_root / f"{cache_name}.npy"
        done_path = cache_root / f"{cache_name}.done.npy"
        metadata_path = cache_root / f"{cache_name}.json"
        expected = self._metadata(texts)

        if not self._cache_matches(metadata_path, vectors_path, done_path, expected):
            self._initialize_cache(vectors_path, done_path, metadata_path, expected)

        vectors = np.load(vectors_path, mmap_mode="r+")
        done = np.load(done_path, mmap_mode="r+")
        pending = np.flatnonzero(~done)
        if progress:
            progress(int(done.sum()), len(texts))

        for offset in range(0, len(pending), self.batch_size):
            indices = pending[offset : offset + self.batch_size]
            batch = [texts[int(index)] for index in indices]
            embeddings = self.embed_batch(batch)
            vectors[indices] = embeddings
            vectors.flush()
            done[indices] = True
            done.flush()
            if progress:
                progress(int(done.sum()), len(texts))

        return np.load(vectors_path, mmap_mode="r")

    def embed_batch(self, texts: Sequence[str]) -> FloatMatrix:
        payload = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": text}]},
                    "output_dimensionality": self.dimension,
                }
                for text in texts
            ]
        }
        body = self._post_json(payload)
        embeddings = body.get("embeddings", [])
        if len(embeddings) != len(texts):
            raise RuntimeError(
                f"Gemini returned {len(embeddings)} embeddings for {len(texts)} inputs"
            )
        matrix = np.asarray([item["values"] for item in embeddings], dtype=np.float32)
        if matrix.shape != (len(texts), self.dimension):
            raise RuntimeError(f"Unexpected Gemini embedding shape: {matrix.shape}")
        usage = body.get("usageMetadata", {})
        self.prompt_tokens += int(usage.get("promptTokenCount", 0))
        return matrix

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=self.timeout_seconds,
                    context=self.ssl_context,
                ) as response:
                    self.request_count += 1
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code not in RETRYABLE_HTTP_CODES or attempt == self.max_retries:
                    raise RuntimeError(
                        f"Gemini embeddings failed: HTTP {exc.code}: {detail}"
                    ) from exc
            except urllib.error.URLError as exc:
                detail = str(exc)
                if attempt == self.max_retries:
                    raise RuntimeError(f"Gemini embeddings failed: {detail}") from exc
            delay = min(60.0, 2**attempt) + random.uniform(0.0, 0.5)
            time.sleep(delay)
        raise AssertionError("retry loop exited unexpectedly")

    def _metadata(self, texts: Sequence[str]) -> dict[str, Any]:
        return _embedding_metadata(texts, model=self.model, dimension=self.dimension)

    @staticmethod
    def _cache_matches(
        metadata_path: Path,
        vectors_path: Path,
        done_path: Path,
        expected: dict[str, Any],
    ) -> bool:
        if not metadata_path.exists() or not vectors_path.exists() or not done_path.exists():
            return False
        try:
            actual = json.loads(metadata_path.read_text(encoding="utf-8"))
            vectors = np.load(vectors_path, mmap_mode="r")
            done = np.load(done_path, mmap_mode="r")
        except (OSError, ValueError, json.JSONDecodeError):
            return False
        return (
            actual == expected
            and vectors.shape == (expected["count"], expected["dimension"])
            and done.shape == (expected["count"],)
        )

    @staticmethod
    def _initialize_cache(
        vectors_path: Path,
        done_path: Path,
        metadata_path: Path,
        metadata: dict[str, Any],
    ) -> None:
        for path in (vectors_path, done_path, metadata_path):
            path.unlink(missing_ok=True)
        vectors = np.lib.format.open_memmap(
            vectors_path,
            mode="w+",
            dtype=np.float32,
            shape=(metadata["count"], metadata["dimension"]),
        )
        done = np.lib.format.open_memmap(
            done_path,
            mode="w+",
            dtype=np.bool_,
            shape=(metadata["count"],),
        )
        vectors[:] = 0
        done[:] = False
        vectors.flush()
        done.flush()
        temporary = metadata_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        temporary.replace(metadata_path)
