"""WorldLab model package 1.0. Discovery never imports model code or Torch."""

import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from sdk.bc_features import contract as features
from sdk.rgb_pair_io import CAMERAS, SHAPE

ADAPTER = "worldlab.lerobot_act"
WEIGHTS = "weights/model.safetensors"
STATS = "config/normalization.json"
CHECKS = "checksums.json"
COVERAGE = "config/coverage.json"
FILES = {
    "policy.json",
    "contract.json",
    "provenance.json",
    "training_envelope.json",
    "environment.lock",
    STATS,
    WEIGHTS,
}
VIEWS = {"dual": CAMERAS, "wrist": CAMERAS[:1], "state": ()}
SLUG = r"[a-z0-9][a-z0-9._-]{0,62}"
HEX = r"[a-f0-9]{64}"


def canonical(data):
    """Stable UTF-8 bytes, including LF, independent of text-mode translation."""
    return (
        json.dumps(
            data,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def portable(data):
    if isinstance(data, dict):
        for k, v in data.items():
            portable(k)
            portable(v)
    elif isinstance(data, list):
        for item in data:
            portable(item)
    elif isinstance(data, str):
        require(
            not re.search(
                r"[:\\\x00-\x1f]|(?:^|\s|[=\"'(])[/~]|(?:^|/)\.\.?(?:/|$)|//", data
            ),
            "non-portable string",
        )
    elif type(data) is float:
        require(math.isfinite(data), "non-finite number")


def read_json(raw):
    data = json.loads(raw.decode("utf8"))
    require(isinstance(data, dict) and raw == canonical(data), "non-canonical JSON")
    portable(data)
    return data


def policy_spec(identifier, version, view):
    return {
        "schema_version": "1.0",
        "id": identifier,
        "version": version,
        "adapter": ADAPTER,
        "variant": view,
        "contract": "contract.json",
        "weights": WEIGHTS,
        "normalization": STATS,
        "envelope": "training_envelope.json",
        "provenance": "provenance.json",
        "environment": "environment.lock",
    }


def contract_spec(view):
    state = view == "state"
    return {
        "schema_version": "1.0",
        "adapter_api": ">=1.0,<2.0",
        "weight_format": "safetensors",
        "architecture": "omx-act-128x2-v1",
        "device": "cpu" if state else "cuda",
        "required_packages": {
            "lerobot": ">=0.4.4,<0.5.0",
            "safetensors": ">=0.4",
            "torch": ">=2.7,<3",
        },
        "robot": "omx_f",
        "task": "pick_and_place",
        "physics_hz": 1000,
        "servo_hz": 100,
        "decision_hz": 20,
        "action": "absolute_joint_rad",
        "interpolation": "linear_5",
        "chunk_size": 24,
        "temporal_ensemble": 0.01,
        "features": features("privileged_state" if state else "vision"),
        "cameras": [
            {"id": k, "shape": list(SHAPE), "format": "RGB8"} for k in VIEWS[view]
        ],
        "normalization": "center_only_low_variance_v1",
        "lock_constant_axes": True,
    }


def numeric(values, n, positive=False):
    require(
        isinstance(values, list)
        and len(values) == n
        and all(
            type(v) in (int, float) and math.isfinite(v) and (v > 0 or not positive)
            for v in values
        ),
        "invalid numeric vector",
    )


def validate_stats(data, view):
    require(
        canonical(data["features"]) == canonical(contract_spec(view)["features"]),
        "feature order",
    )
    locked = data["locked"]
    require(
        isinstance(locked, list)
        and len(locked) == 6
        and all(type(v) is bool for v in locked),
        "invalid axis locks",
    )
    fields = {"observation.state": 14, "action": 6}
    if view == "state":
        fields["observation.environment_state"] = 10
        values = data["stats"]
        require(set(values) == set(fields), "state stats")
    else:
        require(
            data["keys"] == ["observation.images." + c for c in VIEWS[view]],
            "camera order",
        )
        numeric(data["mean"], 3)
        numeric(data["std"], 3, True)
        values = data
    for name, n in fields.items():
        for field in ("mean", "std", "observed_std"):
            numeric(values[name][field], n, field == "std")
        require(all(x >= 0 for x in values[name]["observed_std"]), "negative deviation")
    require(
        locked == [s == 0 for s in values["action"]["observed_std"]],
        "axis locks disagree",
    )


def validate_envelope(data):
    require(
        data["schema_version"] == "1.0"
        and data["reference_frame"] == "omx_workspace_origin",
        "reference frame",
    )
    regions = data["regions"]
    require(
        isinstance(regions, list)
        and data["status"] == ("declared" if regions else "unknown"),
        "envelope status",
    )
    seen = set()
    for region in regions:
        require(
            re.fullmatch(SLUG, region["id"]) and region["id"] not in seen,
            "duplicate or invalid region",
        )
        seen.add(region["id"])
        require(
            type(region["independent"]) is bool
            and re.fullmatch(SLUG, region["contact_policy"]),
            "invalid region",
        )
        block = region["block"]
        numeric([block["mass_kg"]], 1, True)
        require(
            re.fullmatch(r"[0-9a-fA-F]{6}", block["color"])
            and block["orientation"] == "radial",
            "invalid block",
        )
        if "pair_friction" in region:
            pairs = region["pair_friction"]
            require(isinstance(pairs, dict) and bool(pairs), "missing contact pairs")
            for geom, values in pairs.items():
                require(re.fullmatch(SLUG, geom), "invalid pair geom")
                numeric(values, 5)
                require(min(values) >= 0, "negative friction")
        if "lighting" in region:
            light = region["lighting"]
            require(
                set(light) == {"profile", "sun", "color"}
                and re.fullmatch(HEX, light["profile"])
                and re.fullmatch("[0-9a-f]{6}", light["color"]),
                "lighting",
            )
            numeric([light["sun"]], 1)
            require(light["sun"] >= 0, "sun energy")
        for role in ("block", "goal"):
            for name in ("radius_m", "yaw_rad"):
                span = region[role][name]
                numeric(span, 2, name == "radius_m")
                require(span[0] <= span[1], "unordered interval")


def validate_coverage(data, env, source):
    from sdk.domain_diff import sector_distance

    regions = {r["id"]: r for r in env["regions"]}
    require(
        data["schema_version"] == "1.0"
        and data["reference_frame"] == env["reference_frame"]
        and source["lineage_confidence"] == "manifest_hashes",
        "unverified coverage",
    )
    samples = data["samples"]
    require(
        isinstance(samples, list) and len(samples) == len(source["seeds"]),
        "coverage length",
    )
    for row, seed in zip(samples, source["seeds"], strict=True):
        require(
            type(row["seed"]) is int
            and row["seed"] == seed
            and row["region"] in regions,
            "coverage lineage",
        )
        for role in ("block", "goal"):
            numeric(row[role], 2)
            require(
                sector_distance(row[role], regions[row["region"]][role]) == 0,
                "sample outside region",
            )


def validate_lineage(data, lock):
    require(
        data["schema_version"] == lock["schema_version"] == "1.0",
        "invalid metadata version",
    )
    require(
        lock["scope"] == "packaging"
        and isinstance(lock["python"], str)
        and isinstance(lock["platform"], str)
        and isinstance(lock["gpu_driver"], list)
        and all(isinstance(x, str) for x in lock["gpu_driver"])
        and (lock["godot_sha256"] is None or re.fullmatch(HEX, lock["godot_sha256"]))
        and isinstance(lock["packages"], dict)
        and all(isinstance(x, str) for x in lock["packages"].values()),
        "environment snapshot",
    )
    confidence = data["lineage_confidence"]
    require(
        confidence in ("partial", "manifest_hashes", "unknown"), "lineage confidence"
    )
    ids = data["seeds"]
    require(
        isinstance(ids, list)
        and all(type(x) is int for x in ids)
        and len(set(ids)) == len(ids),
        "invalid seed list",
    )
    hashes = data["source_manifests"]
    if confidence == "manifest_hashes":
        require(
            len(ids) > 0
            and isinstance(hashes, list)
            and len(hashes) == len(ids)
            and all(re.fullmatch(HEX, h) for h in hashes),
            "invalid manifest list",
        )
    else:
        require(hashes is None, "unverified lineage cannot assert hashes")
    require(
        type(data["init"]) is int
        and re.fullmatch(HEX, data["checkpoint_sha256"])
        and re.fullmatch(HEX, data["metadata_sha256"])
        and (
            data["profile_sha256"] is None or re.fullmatch(HEX, data["profile_sha256"])
        ),
        "missing checkpoint identity",
    )


def regular(path):
    info = path.lstat()
    return not (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def validate(folder, *, retain=False):
    folder = Path(folder)
    require(regular(folder) and regular(folder.parent), "package link")
    found = set()
    # Only descend into known directories. Never open a path supplied by metadata.
    for base in (folder, folder / "config", folder / "weights"):
        for item in base.iterdir():
            require(regular(item), "package link")
            if item in (folder / "config", folder / "weights") and item.is_dir():
                continue
            require(item.is_file(), "unexpected directory")
            found.add(item.relative_to(folder).as_posix())
    files = FILES | ({COVERAGE} if COVERAGE in found else set())
    require(found == files | {CHECKS}, "missing or unexpected package files")
    index = (folder / CHECKS).read_bytes()
    sums = read_json(index)
    require(set(sums) == files, "checksum index")
    docs = {}
    for name in sorted(files):
        raw = (folder / name).read_bytes()
        require(digest(raw) == sums[name], "checksum mismatch " + name)
        if name != WEIGHTS:
            docs[name] = read_json(raw)
        elif retain:
            docs[name] = raw
    try:
        meta = docs["policy.json"]
        view = meta["variant"]
        require(
            view in VIEWS
            and re.fullmatch(SLUG, folder.parent.name)
            and re.fullmatch(r"\d+\.\d+\.\d+", folder.name),
            "package identity",
        )
        require(
            canonical(meta)
            == canonical(policy_spec(folder.parent.name, folder.name, view)),
            "unsupported package or adapter",
        )
        require(
            canonical(docs["contract.json"]) == canonical(contract_spec(view)),
            "incompatible ACT contract",
        )
        validate_stats(docs[STATS], view)
        validate_envelope(docs["training_envelope.json"])
        validate_lineage(docs["provenance.json"], docs["environment.lock"])
        if COVERAGE in docs:
            validate_coverage(
                docs[COVERAGE], docs["training_envelope.json"], docs["provenance.json"]
            )
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("invalid package schema") from exc
    return docs, digest(index)


@dataclass(frozen=True)
class Package:
    path: Path
    fingerprint: str
    view: str
    init: int

    @property
    def key(self):
        return f"package/{self.path.parent.name}/{self.path.name}"

    @property
    def gt(self):
        return self.view == "state"

    @property
    def family(self):
        return "State" if self.gt else "Vision"

    @property
    def name(self):
        return self.view

    def load(self, env=None):
        from sdk.act_adapter import ACTAdapter

        return ACTAdapter().load(self)


class Registry:
    def __init__(self, workspace=None):
        self.root = (
            Path(
                workspace
                or os.environ.get("WORLDLAB_WORKSPACE")
                or Path(__file__).resolve().parents[1] / "workspace"
            )
            / "models"
        )
        self.errors = {}

    def scan(self):
        result = {}
        self.errors.clear()
        # One atomic rename publishes the three policies and their matched data and scores.
        for run in (self.root.parent / "experiments").glob("*"):
            if (
                not re.fullmatch("[0-9a-f]{32}", run.name)
                or not regular(run)
                or not (run / "manifest.json").is_file()
            ):
                continue
            if not (run / "models").is_dir() or not regular(run / "models"):
                continue
            for arm in ("m0", "m1", "m2"):
                path = run / "models" / (arm + "-" + run.name) / "2.0.0"
                try:
                    docs, fp = validate(path)
                    pkg = Package(
                        path,
                        fp,
                        docs["policy.json"]["variant"],
                        docs["provenance.json"]["init"],
                    )
                    result[pkg.key] = pkg
                except (ValueError, OSError, RecursionError) as exc:
                    self.errors[path] = str(exc)
        if not self.root.exists():
            return result
        for parent in sorted(self.root.iterdir()):
            if (
                parent.name.startswith(".")
                or not parent.is_dir()
                or not regular(parent)
            ):
                continue
            for path in sorted(parent.iterdir()):
                if path.name.startswith(".") or not path.is_dir():
                    continue
                try:
                    docs, fp = validate(path)
                    item = Package(
                        path,
                        fp,
                        docs["policy.json"]["variant"],
                        docs["provenance.json"]["init"],
                    )
                    require(item.key not in result, "duplicate registered experiment")
                    result[item.key] = item
                except (ValueError, OSError, RecursionError) as exc:
                    self.errors[path] = str(exc)
        return result
