import unittest

import numpy as np

from labnorm.vector_index import (
    cosine_score_matrix,
    cosine_top_k,
    cosine_top_k_with_row_replacements,
)


class VectorIndexTest(unittest.TestCase):
    def test_returns_candidates_in_descending_cosine_order(self) -> None:
        documents = np.asarray([[1, 0], [0.8, 0.2], [0, 1]], dtype=np.float32)
        queries = np.asarray([[1, 0]], dtype=np.float32)

        indices, scores = cosine_top_k(queries, documents, top_k=2)

        self.assertEqual(indices.tolist(), [[0, 1]])
        self.assertGreater(scores[0, 0], scores[0, 1])

    def test_returns_full_cosine_score_matrix(self) -> None:
        documents = np.asarray([[1, 0], [0, 1]], dtype=np.float32)
        queries = np.asarray([[1, 0]], dtype=np.float32)

        scores = cosine_score_matrix(queries, documents)

        np.testing.assert_allclose(scores, [[1.0, 0.0]])

    def test_rejects_dimension_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "dimensions do not match"):
            cosine_top_k(
                np.zeros((1, 2), dtype=np.float32),
                np.zeros((1, 3), dtype=np.float32),
                top_k=1,
            )

    def test_row_replacement_removes_leaked_target_vector(self) -> None:
        documents = np.asarray([[1, 0], [0.8, 0.2], [0, 1]], dtype=np.float32)
        queries = np.asarray([[1, 0]], dtype=np.float32)
        replacements = np.asarray([[0, 1]], dtype=np.float32)

        indices, _, target_ranks = cosine_top_k_with_row_replacements(
            queries,
            documents,
            np.asarray([0], dtype=np.int64),
            replacements,
            top_k=2,
        )

        self.assertEqual(indices[0, 0], 1)
        self.assertEqual(target_ranks.tolist(), [2])


if __name__ == "__main__":
    unittest.main()
