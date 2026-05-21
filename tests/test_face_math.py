import unittest

import numpy as np

from core.face_engine import calculate_master_embedding, cosine_similarity


class FaceMathTests(unittest.TestCase):
    def test_calculate_master_embedding_normalizes_result(self):
        embeddings = [
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            np.array([1.0, 1.0, 0.0], dtype=np.float32),
        ]

        master = calculate_master_embedding(embeddings)

        self.assertAlmostEqual(float(np.linalg.norm(master)), 1.0, places=6)

    def test_cosine_similarity_returns_highest_for_matching_vector(self):
        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        db = np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )

        similarities = cosine_similarity(query, db)

        self.assertEqual(int(np.argmax(similarities)), 1)
        self.assertAlmostEqual(float(similarities[1]), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()

