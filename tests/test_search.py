import unittest
from pathlib import Path

import numpy as np

from src.descriptors import shape_vector, skeleton_vector
from src.preprocess import load_mask
from src.search import distance

ROOT = Path(__file__).resolve().parents[1]


class TestDescriptors(unittest.TestCase):
    def test_square_shape(self):
        # Carré 10x10 : le taux de remplissage vaut 1 et la circularité est élevée
        mask = np.zeros((20, 20), np.uint8)
        mask[5:15, 5:15] = 255
        v = shape_vector(mask)
        self.assertAlmostEqual(v[0], 1.0)          # l'aire remplit toute la boîte englobante
        self.assertGreater(v[2], 0.7)              # circularité proche de 1 pour une forme carrée
        self.assertTrue(np.isfinite(v).all())

    def test_skeleton_line(self):
        # Ligne horizontale : 2 extrémités, aucune jonction
        mask = np.zeros((30, 30), np.uint8)
        mask[15, 5:25] = 255
        v = skeleton_vector(mask)
        self.assertEqual(v[1], 2)                  # deux points terminaux
        self.assertEqual(v[2], 0)                  # aucune jonction
        self.assertGreater(v[0], 15)               # longueur ~ longueur de la ligne

    def test_empty_mask_safe(self):
        # Un masque vide ne doit pas provoquer d'erreur
        mask = np.zeros((10, 10), np.uint8)
        self.assertTrue(np.isfinite(shape_vector(mask)).all())

    def test_dataset_mask_loads(self):
        # Vérifie qu'une image du dataset se charge correctement
        mask = load_mask(ROOT / "dataset" / "Formes" / "apple-1.jpg")
        self.assertTrue(mask.any())
        self.assertEqual(mask.ndim, 2)


class TestDistance(unittest.TestCase):
    def test_metrics(self):
        # Vérifie les deux distances et le rejet d'une métrique inconnue
        q = np.array([[0.0, 0.0]])
        v = np.array([[3.0, 4.0], [1.0, 1.0]])
        np.testing.assert_allclose(distance(q, v, "euclidean"), [5.0, np.sqrt(2)])
        np.testing.assert_allclose(distance(q, v, "manhattan"), [7.0, 2.0])
        with self.assertRaises(ValueError):
            distance(q, v, "cosine")


if __name__ == "__main__":
    unittest.main()
