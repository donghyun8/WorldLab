"""Geometry-only negative controls and independent exact composite reference."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh as tm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.as02.mass import composite
from tools.as02.reference import exact


class TestInsert(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((ROOT / "assets/as02/revisions.json").read_bytes())
        self.parent = tm.creation.box(extents=[0.05, 0.04, 0.03])

    def test_reject_invalid(self):
        for coords in (
            [[0, 0, 0], [0, 1, 0]],
            [[0, 0, 5]],
            [[0, 11, 0]],
            [[float("nan"), 0, 0]],
        ):
            with self.subTest(coords=coords), self.assertRaises(ValueError):
                composite(self.parent, self.spec, coords)
        for density in (0, -1, float("inf"), True):
            self.spec["insert"]["kg_m3"] = density
            with self.assertRaises(ValueError):
                composite(self.parent, self.spec, [[0, 0, 0]])

    def test_disjoint_reference(self):
        for label, row in self.spec["revisions"].items():
            result = composite(self.parent, self.spec, row["centers_mm"])
            mass, c, tensor = exact(label)
            self.assertLessEqual(abs(result["mass"] / mass - 1), 3e-15)
            self.assertLessEqual(np.linalg.norm(result["com"] - c), 1e-16)
            self.assertLessEqual(
                np.linalg.norm(result["tensor"] - tensor) / np.linalg.norm(tensor),
                3e-15,
            )

    def test_signed_contrast(self):
        for density in (100, 500, 7500):
            self.spec["insert"]["kg_m3"] = density
            result = composite(self.parent, self.spec, [[9, 7, 4]])
            self.assertAlmostEqual(result["mass"], 0.025 + density * 1e-5, places=15)
            self.assertEqual(np.sign(result["com"][0]), np.sign(density - 500))


if __name__ == "__main__":
    unittest.main()
