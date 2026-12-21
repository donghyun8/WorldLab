"""Initial layout only. All coordinates are metres in the OMX workspace XY frame."""

from math import atan2, cos, dist, hypot, isfinite, sin, tau

# Roundoff when subtracting the workspace origin and projecting boundary points.
EPS_M = 1e-12


def sector_distance(xy, sector):
    """Exact Euclidean distance to a closed annular sector, including seam crossings."""
    x, y = xy
    inner, outer = sector["radius_m"]
    a, b = sector["yaw_rad"]
    r = hypot(x, y)
    if (atan2(y, x) - a) % tau <= b - a:
        # The closest arc point lies on this ray (or the point is already inside).
        d = max(inner - r, r - outer, 0.0)
    else:
        # Both arcs attain their minima at endpoints of the two radial segments.
        def segment(t):
            u, v = cos(t), sin(t)
            p = min(outer, max(inner, x * u + y * v))
            return hypot(x - p * u, y - p * v)

        d = min(segment(a), segment(b))
    return 0.0 if d <= EPS_M else d


def recorded_pairs(cfg):
    """Compare every pad hull and the work surface, including anisotropic components."""
    pairs = {}
    for row in cfg["contact_pairs"]:
        if row["roles"][0] != "Prop" or row["geoms"][0] != "block":
            raise ValueError("unsupported interface")
        key = row["geoms"][1]
        if key in pairs or row["policy"] != cfg["contact_policy"]["id"]:
            raise ValueError("inconsistent pair")
        pairs[key] = row["friction"]
    return pairs


def conditions(region):
    return {
        "mass_kg": region["block"]["mass_kg"],
        "color": region["block"]["color"].lower(),
        "contact_policy": region["contact_policy"],
        "pair_friction": region.get("pair_friction"),
        "lighting": region.get("lighting"),
    }


class Domain:
    def __init__(self, regions=(), samples=()):
        self.regions = regions
        self.demos = [(row["seed"], (*row["block"], *row["goal"])) for row in samples]

    def inspect(self, block, goal, actual):
        """Distance on paired XY×XY. Never splice coordinates or conditions across rows."""
        query = (*block, *goal)
        if len(query) != 4 or not all(map(isfinite, query)):
            raise ValueError("invalid initial layout")
        nearest, seed = min(
            ((dist(query, p), seed) for seed, p in self.demos), default=(None, None)
        )
        out = {
            "status": "unknown",
            "region": None,
            "distance_m": None,
            "block_m": None,
            "goal_m": None,
            "nearest_demo_dist": nearest,
            "demo_seed": seed,
            "differences": [],
            "missing": [],
        }
        best = None
        for region in self.regions:
            db = sector_distance(block, region["block"])
            dg = sector_distance(goal, region["goal"])
            diff = [name for name, d in (("block", db), ("goal", dg)) if d]
            missing = []
            for key, expected in conditions(region).items():
                if expected is None or actual.get(key) is None:
                    missing.append(key)
                elif expected != actual[key]:
                    diff.append(key)
            if not region["independent"]:
                missing.append("coupling")
            # At the same spatial distance prefer a jointly valid region to a mismatch.
            key = (hypot(db, dg), bool(diff), len(missing), len(diff), region["id"])
            if best is None or key < best:
                best = key
                out.update(
                    status="outside" if diff else ("partial" if missing else "inside"),
                    region=region["id"],
                    distance_m=key[0],
                    block_m=db,
                    goal_m=dg,
                    differences=diff,
                    missing=missing,
                )
        return out
