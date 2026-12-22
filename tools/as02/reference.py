"""Independent reference: exact disjoint voxels in drawing coordinates, then Euler's equations."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import pairwise, product

import numpy as np


@lru_cache(maxsize=3)
def exact(label):
    """Freeze the A4 drawing separately from the importer's input and its signed moments."""
    center = {"A": None, "B": (0, 0, 0), "C": (9, 7, 4)}[label]
    axes = []
    for axis, (outer, inner) in enumerate(zip((50, 40, 30), (25, 20, 20), strict=True)):
        cuts = [F(-outer, 2000), F(outer, 2000)]
        if center:
            cuts[1:1] = [F(2 * center[axis] + sign * inner, 2000) for sign in (-1, 1)]
        axes.append(list(pairwise(cuts)))
    cells = []
    for bounds in product(*axes):
        lengths = [b - a for a, b in bounds]
        midpoint = [(a + b) / 2 for a, b in bounds]
        is_metal = center and all(
            1000 * x == y for x, y in zip(midpoint, center, strict=True)
        )
        mass = (7500 if is_metal else 500) * lengths[0] * lengths[1] * lengths[2]
        cells.append((mass, midpoint, lengths))
    m = sum(c[0] for c in cells)
    com = [sum(mass * x[i] for mass, x, _ in cells) / m for i in range(3)]
    tensor = [[F(0) for _ in com] for _ in com]
    for mass, x, d in cells:
        r = [a - b for a, b in zip(x, com, strict=True)]
        for i, j in product(range(3), repeat=2):
            moment = (
                sum(d[k] ** 2 / 12 + r[k] ** 2 for k in range(3) if k != i)
                if i == j
                else -r[i] * r[j]
            )
            tensor[i][j] += mass * moment
    return float(m), np.array(com, float), np.array(tensor, float)


def rotation_path(tensor, angular_momentum, steps, dt):
    # Conservation of spatial angular momentum. Integrate a rotation matrix
    # rather than the simulator's unit quaternion. Four RK4 substeps per tick.
    inv = np.linalg.inv(tensor)

    def f(R):
        x, y, z = R @ inv @ R.T @ angular_momentum
        return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ R

    R = np.eye(3)
    h = dt / 4
    for _ in range(steps):
        for _ in range(4):
            a = f(R)
            b = f(R + h * a / 2)
            c = f(R + h * b / 2)
            d = f(R + h * c)
            R = R + h * (a + 2 * b + 2 * c + d) / 6
        yield R


def angle(R):
    skew = R - R.T
    return float(np.arctan2(np.linalg.norm(skew) / np.sqrt(2), np.trace(R) - 1))
