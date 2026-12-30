import unittest
import numpy as np
from retrieval import evaluate, rank


class RetrievalTests(unittest.TestCase):
    def test_permuted_captions_and_multiple_positives(self):
        images = np.eye(2)
        texts = [[0, 1], [0, 2], [2, 0], [0, 1]]
        r = evaluate(images, texts, [1, 1, 0, 0], (1, 2))
        self.assertEqual(r, {"T2I_R@1": .75, "T2I_R@2": 1, "I2T_R@1": 1, "I2T_R@2": 1})

    def test_normalization_and_ties(self):
        ids, _ = rank([[1, 0]], [[3, 4], [1, 0], [8, 0]], 3)
        self.assertEqual(ids.tolist(), [[1, 2, 0]])

    def test_bad_inputs(self):
        for q in ([[0, 0]], [[np.nan, 1]]):
            with self.assertRaises(ValueError):
                rank(q, np.eye(2), 1)
        with self.assertRaises(ValueError):
            evaluate(np.eye(2), np.eye(2), [1, 1])
