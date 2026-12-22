"""Run via the geometry interpreter only, with no USD or simulator imports."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh as tm
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import check_com, principal, properties, solid

SOURCE = Path(__file__).resolve().parents[2] / "assets/as01/bracket.stl"


class TestSolid(unittest.TestCase):
    def test_units(self):
        with self.assertRaises(ValueError):
            solid(SOURCE, None)
        with self.assertRaises(ValueError):
            solid(SOURCE, "cm")
        a, b = solid(SOURCE, "mm"), solid(SOURCE, "m")
        self.assertAlmostEqual(b.volume / a.volume, 1e9, places=5)
        np.testing.assert_allclose(a.extents, [0.04, 0.044, 0.032], rtol=0, atol=1e-14)

    def test_invalid_stl(self):
        src = solid(SOURCE, "mm")
        with tempfile.TemporaryDirectory() as temp:
            for variant in (
                "open",
                "flip",
                "invert",
                "repeated",
                "zero_area",
                "nan",
                "nonmanifold",
                "multiple",
            ):
                with self.subTest(variant=variant):
                    v = src.vertices.copy()
                    f = src.faces.copy()
                    if variant == "open":
                        f = f[:-1]
                    if variant == "flip":
                        f[0] = f[0, ::-1]
                    if variant == "invert":
                        f = f[:, ::-1]
                    if variant == "repeated":
                        f = np.vstack([f, f[1]])
                    if variant == "zero_area":
                        f[1, 1] = f[1, 0]
                    if variant == "nonmanifold":
                        f = np.vstack([f, [0, 3, 9]])
                    if variant == "nan":
                        v[0, 0] = np.nan
                    if variant == "multiple":
                        f = np.vstack([f, f + len(v)])
                        v = np.vstack([v, v + 0.1])
                    path = Path(temp) / "bad.stl"
                    tm.Trimesh(v, f, process=False).export(path)
                    with self.assertRaises(ValueError):
                        solid(path, "m")

    def test_com(self):
        v = solid(SOURCE, "mm").vertices
        check_com(v, [0, 0, 0.015])
        check_com(v, v[0])
        with self.assertRaises(ValueError):
            check_com(v, [0, 0.03, 0.01])

    def test_principal(self):
        for diag in [[1, 1, 1], [1, 2, 2], [2, 3, 4]]:
            w, q = principal(np.diag(diag))
            R = Rotation.from_quat(q, scalar_first=True).as_matrix()
            self.assertAlmostEqual(np.linalg.det(R), 1)
            np.testing.assert_allclose((R * w) @ R.T, np.diag(diag), atol=1e-14)
            np.testing.assert_array_equal(q, principal(np.diag(diag))[1])
        for diag in [[1, 1, 3], [0, 1, 1], [-1, 1, 1]]:
            with self.assertRaises(ValueError):
                principal(np.diag(diag))

    def test_rotation(self):
        m = solid(SOURCE, "mm")
        a = properties(m, 1000)
        R = Rotation.from_euler("xyz", [0.31, -0.64, 1.14]).as_matrix()
        shift = [0.087, -0.024, 0.035]
        m.vertices = m.vertices @ R.T + shift
        b = properties(m, 1000)
        np.testing.assert_allclose(b["com"], R @ a["com"] + shift, atol=1e-13)
        np.testing.assert_allclose(
            b["tensor"], R @ a["tensor"] @ R.T, rtol=1e-12, atol=1e-18
        )
        with self.assertRaises(ValueError):
            properties(m, -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
