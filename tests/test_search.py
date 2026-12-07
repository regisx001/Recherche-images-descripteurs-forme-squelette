import unittest
from pathlib import Path

import numpy as np

from src.descriptors import shape_vector, skeleton_vector
from src.preprocess import load_mask
from src.search import distance

ROOT = Path(__file__).resolve().parents[1]


class TestDescriptors(unittest.TestCase):
    def test_square_shape(self):
        mask = np.zeros((20, 20), np.uint8)
        mask[5:15, 5:15] = 255
        v = shape_vector(mask)
        self.assertAlmostEqual(v[0], 1.0)          # area fills its bbox
        self.assertGreater(v[2], 0.7)              # circularity near 1 for a square-ish blob
        self.assertTrue(np.isfinite(v).all())

    def test_skeleton_line(self):
        mask = np.zeros((30, 30), np.uint8)
        mask[15, 5:25] = 255
        v = skeleton_vector(mask)
        self.assertEqual(v[1], 2)                  # two endpoints
        self.assertEqual(v[2], 0)                  # no junction
        self.assertGreater(v[0], 15)               # length ~ line length

    def test_empty_mask_safe(self):
        mask = np.zeros((10, 10), np.uint8)
        self.assertTrue(np.isfinite(shape_vector(mask)).all())

    def test_dataset_mask_loads(self):
        mask = load_mask(ROOT / "dataset" / "Formes" / "apple-1.jpg")
        self.assertTrue(mask.any())
        self.assertEqual(mask.ndim, 2)


class TestDistance(unittest.TestCase):
    def test_metrics(self):
        q = np.array([[0.0, 0.0]])
        v = np.array([[3.0, 4.0], [1.0, 1.0]])
        np.testing.assert_allclose(distance(q, v, "euclidean"), [5.0, np.sqrt(2)])
        np.testing.assert_allclose(distance(q, v, "manhattan"), [7.0, 2.0])
        with self.assertRaises(ValueError):
            distance(q, v, "cosine")


if __name__ == "__main__":
    unittest.main()
