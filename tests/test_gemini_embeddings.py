from __future__ import annotations

import numpy as np

from labnorm.gemini_embeddings import GeminiEmbeddingClient, embedding_cache_is_complete


def test_embedding_cache_completeness_requires_matching_finished_matrix(
    monkeypatch, tmp_path
) -> None:
    texts = ["alpha", "beta"]
    client = GeminiEmbeddingClient(api_key="x" * 20, dimension=3, batch_size=2)
    monkeypatch.setattr(
        client,
        "embed_batch",
        lambda batch: np.ones((len(batch), 3), dtype=np.float32),
    )

    client.embed_cached(texts, tmp_path, "reference")

    assert embedding_cache_is_complete(texts, tmp_path, "reference", dimension=3)
    assert not embedding_cache_is_complete(
        ["changed", "catalog"], tmp_path, "reference", dimension=3
    )

    done = np.load(tmp_path / "reference.done.npy", mmap_mode="r+")
    done[0] = False
    done.flush()
    assert not embedding_cache_is_complete(texts, tmp_path, "reference", dimension=3)
