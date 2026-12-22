"""AS-02 parent/insert volume integration. Executed by the AS-01 geometry interpreter."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import trimesh as tm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.as01.geometry import check_com, pack, principal, properties, solid


def box(spec):
    size = np.asarray(spec["size_mm"], float) * 0.001
    rho = spec["kg_m3"]
    if (
        size.shape != (3,)
        or not np.isfinite(size).all()
        or min(size) <= 0
        or type(rho) not in (float, int)
        or not 0 < rho < np.inf
    ):
        raise ValueError("positive SI box parameters required")
    return size, rho


def composite(parent, design, centers_mm):
    # An axis-aligned box has an exact AABB containment and intersection test.
    size, rho = box(design["bulk"])
    dim, core_density = box(design["insert"])
    if not np.allclose(
        parent.bounds, [-size / 2, size / 2], rtol=0, atol=1e-14
    ) or not np.isclose(parent.volume, np.prod(size), rtol=1e-14, atol=0):
        raise ValueError("only a solid axis-aligned parent box is supported")
    outer = properties(parent, rho)
    correction = core_density - rho
    components = [(outer["mass"], np.array(outer["com"]), np.array(outer["tensor"]))]
    centers = []
    for point in centers_mm:
        c = np.asarray(point, float) * 0.001
        if (
            c.shape != (3,)
            or not np.isfinite(c).all()
            or np.any(abs(c) + dim / 2 >= size / 2)
        ):
            raise ValueError("insert must be fully buried")
        if any(np.all(abs(c - q) < dim) for q in centers):
            raise ValueError("overlapping inserts")
        centers.append(c)
        unit = properties(tm.creation.box(extents=dim).apply_translation(c), 1.0)
        components.append(
            (
                correction * unit["volume_m3"],
                np.asarray(unit["com"]),
                correction * np.array(unit["tensor"]),
            )
        )
    mass = sum(m for m, _, _ in components)
    com = sum(m * c for m, c, _ in components) / mass
    check_com(parent.vertices, com)
    tensor = np.zeros((3, 3))
    for m, c, I in components:
        r = c - com
        tensor += I + m * ((r @ r) * np.eye(3) - np.outer(r, r))
    diagonal, axes = principal(tensor)
    return {
        "mass": mass,
        "volume_m3": outer["volume_m3"],
        "com": com.tolist(),
        "tensor": tensor.tolist(),
        "diagonal": diagonal.tolist(),
        "axes": axes.tolist(),
        "method": "parent_plus_density_contrast",
        "components_kg": [m for m, _, _ in components],
        "delta_kg_m3": correction,
        "insert_centers_mm": centers_mm,
    }


def generate(root):
    design = json.loads((root / "revisions.json").read_bytes())
    source = root / "outer.stl"
    tm.creation.box(extents=design["bulk"]["size_mm"]).export(source)
    outer = solid(source, "mm")
    geometry = pack(outer)
    for name, row in design["revisions"].items():
        src = {
            "source_sha256": sha256(source.read_bytes()).hexdigest(),
            "unit": "mm",
            "visual": geometry,
            "hulls": [geometry],
            "mass": composite(outer, design, row["centers_mm"]),
        }
        folder = root / name
        folder.mkdir()
        (folder / "geometry.json").write_text(
            json.dumps(src, sort_keys=True, allow_nan=False)
        )


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
