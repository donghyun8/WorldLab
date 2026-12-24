"""Initial layout only. All coordinates are metres in the OMX workspace XY frame."""

from math import atan2, cos, dist, hypot, isfinite, radians, sin, tau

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


# Every policy trained before W1 saw exactly one 25 g block. Packages stay untouched.
TRAINED_ASSET = {"id": "block_25g", "version": "1.0.0"}


def asset_of(cfg):
    """Registry identity of the current payload, including frozen legacy scenes."""
    if "world" in cfg:
        return cfg["world"]["assets"][cfg["contact_policy"]["roles"]["Prop"]]
    if "rigid_payload" in cfg:
        revision = cfg["rigid_payload"]["asset"].get("revision")
        return {"id": "as02_" + revision.lower() if revision else "as01_u", "version": "1.0.0"}
    return TRAINED_ASSET


def describe(robot):
    """Compiled conditions of any payload. Report what cannot be compared, never raise."""
    m, name = robot.model, robot.payload
    out = {
        "asset": asset_of(robot.cfg),
        "other_objects": max(0, len(robot.cfg.get("world", {}).get("assets", [0])) - 1),
        "mass_kg": float(m.body(name).mass[0]),
        "color": robot.obj["color"].lower(),
        "contact_policy": robot.cfg["contact_policy"]["id"],
        "unsupported": [],
    }
    world = robot.cfg.get("world")
    if world and {k: out["asset"][k] for k in TRAINED_ASSET} == TRAINED_ASSET:
        row = next(r for r in world["spec"]["instances"] if r["id"] == name)
        if not row["overrides"]:
            # tests/test_w1.py proves the registered block has the same seven rows.
            out["contact_policy"] = "p1b-v1"
    if world:
        # Every trained layout pointed the object at the robot. Half a turn looks the same.
        off = robot.object_yaw[0] + robot.p["yaw_rad"]
        out["orientation"] = "radial" if abs(sin(off)) <= sin(radians(1)) else "rotated"
        if world.get("start", {}).get("fallen"):
            out["orientation"] = "fallen"
    pairs = {}
    for a, b, friction in zip(m.pair_geom1, m.pair_geom2, m.pair_friction, strict=True):
        owners = [m.body(m.geom_bodyid[g]).name for g in (a, b)]
        if name not in owners:
            continue
        other = b if owners[0] == name else a
        if m.body_dofnum[m.geom_bodyid[other]] == 6:
            continue  # another free object, already counted above
        key, row = m.geom(other).name, friction.tolist()
        if pairs.setdefault(key, row) != row:
            out["unsupported"].append("pair_friction")
    out["pair_friction"] = pairs
    return out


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
        changed = []
        trained = {"asset": TRAINED_ASSET, "other_objects": 0, "orientation": "radial"}
        for key, default in trained.items():
            now = actual.get(key, default)
            if key == "asset":
                now = {k: now[k] for k in default}
            if now != default:
                changed.append(key)
                if key == "asset":
                    out["asset"] = {"trained": default["id"], "now": now["id"]}
                    if now["id"] == default["id"]:
                        out["asset"] = {
                            k: v["id"] + " " + v["version"]
                            for k, v in (("trained", default), ("now", now))
                        }
        out["differences"] = list(changed)
        best = None
        for region in self.regions:
            db = sector_distance(block, region["block"])
            dg = sector_distance(goal, region["goal"])
            diff = changed + [name for name, d in (("block", db), ("goal", dg)) if d]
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
        if actual.get("unsupported"):
            out["status"] = "unsupported"
        return out
