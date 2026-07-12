from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


FloatMatrix = NDArray[np.float32]
IntMatrix = NDArray[np.int64]


def cosine_score_matrix(
    queries: FloatMatrix,
    documents: FloatMatrix,
    query_batch_size: int = 16,
) -> FloatMatrix:
    if queries.ndim != 2 or documents.ndim != 2:
        raise ValueError("queries and documents must be two-dimensional matrices")
    if queries.shape[1] != documents.shape[1]:
        raise ValueError("query and document dimensions do not match")
    document_norms = np.linalg.norm(documents, axis=1)
    document_norms[document_norms == 0] = 1
    scores = np.empty((queries.shape[0], documents.shape[0]), dtype=np.float32)
    for start in range(0, queries.shape[0], query_batch_size):
        stop = min(start + query_batch_size, queries.shape[0])
        query_batch = queries[start:stop]
        query_norms = np.linalg.norm(query_batch, axis=1)
        query_norms[query_norms == 0] = 1
        scores[start:stop] = (query_batch @ documents.T) / (
            query_norms[:, np.newaxis] * document_norms[np.newaxis, :]
        )
    return scores


def cosine_top_k(
    queries: FloatMatrix,
    documents: FloatMatrix,
    top_k: int,
    query_batch_size: int = 16,
) -> tuple[IntMatrix, FloatMatrix]:
    if queries.ndim != 2 or documents.ndim != 2:
        raise ValueError("queries and documents must be two-dimensional matrices")
    if queries.shape[1] != documents.shape[1]:
        raise ValueError("query and document dimensions do not match")
    if not 0 < top_k <= documents.shape[0]:
        raise ValueError("top_k must be between 1 and the document count")

    document_norms = np.linalg.norm(documents, axis=1)
    document_norms[document_norms == 0] = 1
    result_indices = np.empty((queries.shape[0], top_k), dtype=np.int64)
    result_scores = np.empty((queries.shape[0], top_k), dtype=np.float32)

    for start in range(0, queries.shape[0], query_batch_size):
        stop = min(start + query_batch_size, queries.shape[0])
        query_batch = queries[start:stop]
        query_norms = np.linalg.norm(query_batch, axis=1)
        query_norms[query_norms == 0] = 1
        similarities = (query_batch @ documents.T) / (
            query_norms[:, np.newaxis] * document_norms[np.newaxis, :]
        )
        unsorted = np.argpartition(similarities, -top_k, axis=1)[:, -top_k:]
        unsorted_scores = np.take_along_axis(similarities, unsorted, axis=1)
        order = np.argsort(unsorted_scores, axis=1)[:, ::-1]
        result_indices[start:stop] = np.take_along_axis(unsorted, order, axis=1)
        result_scores[start:stop] = np.take_along_axis(unsorted_scores, order, axis=1)

    return result_indices, result_scores


def cosine_top_k_with_row_replacements(
    queries: FloatMatrix,
    documents: FloatMatrix,
    replacement_indices: IntMatrix,
    replacements: FloatMatrix,
    top_k: int,
    query_batch_size: int = 16,
) -> tuple[IntMatrix, FloatMatrix, IntMatrix]:
    if replacement_indices.shape != (queries.shape[0],):
        raise ValueError("replacement_indices must contain one index per query")
    if replacements.shape != queries.shape:
        raise ValueError("replacements must match the query matrix shape")
    if np.any(replacement_indices < 0) or np.any(replacement_indices >= documents.shape[0]):
        raise ValueError("replacement index is outside the document matrix")
    if queries.shape[1] != documents.shape[1]:
        raise ValueError("query and document dimensions do not match")
    if not 0 < top_k <= documents.shape[0]:
        raise ValueError("top_k must be between 1 and the document count")

    document_norms = np.linalg.norm(documents, axis=1)
    document_norms[document_norms == 0] = 1
    replacement_norms = np.linalg.norm(replacements, axis=1)
    replacement_norms[replacement_norms == 0] = 1
    result_indices = np.empty((queries.shape[0], top_k), dtype=np.int64)
    result_scores = np.empty((queries.shape[0], top_k), dtype=np.float32)
    target_ranks = np.empty(queries.shape[0], dtype=np.int64)

    for start in range(0, queries.shape[0], query_batch_size):
        stop = min(start + query_batch_size, queries.shape[0])
        query_batch = queries[start:stop]
        query_norms = np.linalg.norm(query_batch, axis=1)
        query_norms[query_norms == 0] = 1
        similarities = (query_batch @ documents.T) / (
            query_norms[:, np.newaxis] * document_norms[np.newaxis, :]
        )
        replacement_scores = np.sum(query_batch * replacements[start:stop], axis=1) / (
            query_norms * replacement_norms[start:stop]
        )
        local_rows = np.arange(stop - start)
        similarities[local_rows, replacement_indices[start:stop]] = replacement_scores
        target_ranks[start:stop] = 1 + np.sum(
            similarities > replacement_scores[:, np.newaxis], axis=1
        )
        unsorted = np.argpartition(similarities, -top_k, axis=1)[:, -top_k:]
        unsorted_scores = np.take_along_axis(similarities, unsorted, axis=1)
        order = np.argsort(unsorted_scores, axis=1)[:, ::-1]
        result_indices[start:stop] = np.take_along_axis(unsorted, order, axis=1)
        result_scores[start:stop] = np.take_along_axis(unsorted_scores, order, axis=1)

    return result_indices, result_scores, target_ranks
