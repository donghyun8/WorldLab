"""Offline migration of three trusted WorldLab P1-E checkpoints. Never loaded at runtime."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from core.ipc import ROOT
from sdk.policy_package import (
    CHECKS,
    COVERAGE,
    STATS,
    WEIGHTS,
    Registry,
    canonical,
    contract_spec,
    digest,
    policy_spec,
    read_json,
    require,
    validate,
)

SOURCES = {
    "dual": "P1E/vision/model.pt",
    "wrist": "P1E2/wrist-17/model.pt",
    "state": "P1E/models/hold150-17.pt",
}
IDS = {"dual": "omx-dual-17", "wrist": "omx-wrist-17", "state": "omx-hold150-17"}


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def environment():
    exe = os.environ.get("GODOT_EXE")
    packages = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            packages.setdefault(name.lower(), dist.version)
    gpu = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .splitlines()
    )
    return {
        "schema_version": "1.0",
        "scope": "packaging",
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": packages,
        "cuda": torch.version.cuda,
        "gpu_driver": gpu,
        "godot_sha256": file_hash(Path(exe)) if exe and Path(exe).is_file() else None,
    }


def envelope(src, view, meta, coverage=None, *, dataset=None):
    result = {
        "schema_version": "1.0",
        "reference_frame": "omx_workspace_origin",
        "regions": [],
        "status": "unknown",
    }
    if view == "state":
        return result
    dataset = dataset or src / "P1E"
    raw = (dataset / "profile.json").read_bytes()
    require(digest(raw) == meta["profile"], "profile mismatch")
    profile = json.loads(raw)
    # Derive nominal geometry from recorded scenes, not from the current Studio defaults.
    paths = {
        file_hash(f): f.parent
        for f in (dataset / "rgb").glob("*/episode/manifest.json")
    }
    nominal = None
    for seed, h in zip(meta["seeds"], meta["sources"], strict=True):
        path = paths[h]
        info = (path / "episode.json").read_bytes()
        require(
            digest(info)
            == json.loads((path / "manifest.json").read_bytes())["episode.json"],
            "episode mismatch",
        )
        j = json.loads(info)
        require(
            j["seed"] == seed and j["profile"] == profile and profile["independent"],
            "profile mismatch",
        )
        cfg = j["scene"]
        p = cfg["omx"]
        block = next(o for o in cfg["objects"] if o["id"] == "block")
        if coverage is not None:
            from physics.omx import target
            from sdk.domain_diff import recorded_pairs
            from sensors.camera import digest as profile_id
            from sensors.camera import profile as render_profile

            # Recorded P1-E scenes used the unmodified studio-v1 light preset (sensor.gd).
            tag = j["tag"]["render_profile_id"]
            require(
                tag == profile_id(render_profile("forward_plus", lit=True, studio=True))
                and j["camera"] == "paired_rgb"
                and not j["partial"],
                "unexpected capture",
            )
            lighting = {"profile": tag, "sun": 2.5, "color": "ffe5bf"}
            center = target(dict(p, radius_m=0), False, 0)[:2]
            coverage.append(
                {
                    "seed": seed,
                    "region": "nominal",
                    "block": (block["position_m"][:2] - center).tolist(),
                    "goal": (j["goal_m"][:2] - center).tolist(),
                }
            )
        current = (
            p["home_radius_m"],
            block["mass_kg"],
            block["color"],
            cfg["contact_policy"]["id"],
            recorded_pairs(cfg) if coverage is not None else None,
        )
        require(nominal is None or nominal == current, "unexpected variation in cohort")
        nominal = current
    # Reset overwrites yaw_rad. The nominal 0.34 rad is the frozen P1-E fixture definition.
    r, mass, color, contact, pairs = nominal
    dr, da = profile["radius_delta_m"], profile["yaw_delta_rad"]
    radius = [r - dr, r + dr]
    region = {
        "id": "nominal",
        "independent": True,
        "contact_policy": contact,
        "block": {
            "radius_m": radius,
            "yaw_rad": [-0.34 - da, -0.34 + da],
            "orientation": "radial",
            "mass_kg": mass,
            "color": color,
        },
        "goal": {"radius_m": radius, "yaw_rad": [0.34 - da, 0.34 + da]},
    }
    if coverage is not None:
        region.update(pair_friction=pairs, lighting=lighting)
    return dict(result, regions=[region], status="declared")


def export_weights(params, path):
    # Independent contiguous storage also handles views and tied source tensors.
    tensors = {
        k: params[k]
        .detach()
        .to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        for k in sorted(params)
    }
    save_file(tensors, str(path))


def migrate(src, workspace, lock, view, *, domain=False):
    src = Path(src)
    path = src / SOURCES[view]
    meta = json.loads(path.with_suffix(".json").read_bytes())
    require(
        file_hash(path) == meta["sha256"] and meta["init"] == 17,
        "legacy checkpoint mismatch",
    )
    require(meta["seeds"] == list(range(1000, 1150)), "unexpected seed cohort")
    state = view == "state"
    if state:
        require(meta["name"] == "hold150" and meta["hold"], "unexpected state variant")
    archive = torch.load(path, map_location="cpu", weights_only=True)
    stats = archive["normalization" if state else "stats"]
    policy = policy_spec(IDS[view], "1.1.0" if domain else "1.0.0", view)
    coverage = [] if domain and not state else None
    provenance = {
        "schema_version": "1.0",
        "init": meta["init"],
        "seeds": meta["seeds"],
        "checkpoint_sha256": meta["sha256"],
        "metadata_sha256": file_hash(path.with_suffix(".json")),
        "lineage_confidence": "partial" if state else "manifest_hashes",
        "source_manifests": None if state else meta["sources"],
        "training_environment": "unknown",
        "profile_sha256": meta.get("profile"),
    }
    docs = {
        "policy.json": policy,
        "contract.json": contract_spec(view),
        "environment.lock": lock,
        "provenance.json": provenance,
        "training_envelope.json": envelope(src, view, meta, coverage),
        STATS: stats,
    }
    if coverage is not None:
        docs[COVERAGE] = {
            "schema_version": "1.0",
            "reference_frame": docs["training_envelope.json"]["reference_frame"],
            "samples": coverage,
        }
    return publish(workspace, docs, archive["model"])


def publish(workspace, docs, params):
    policy = docs["policy.json"]
    provenance = docs["provenance.json"]
    parent = Registry(workspace).root / policy["id"]
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / policy["version"]
    with TemporaryDirectory(dir=parent.parent, prefix=".writing-") as temp:
        stage = Path(temp) / policy["id"] / policy["version"]
        for sub in ("config", "weights"):
            (stage / sub).mkdir(parents=True)
        for name, value in docs.items():
            (stage / name).write_bytes(canonical(value))
        export_weights(params, stage / WEIGHTS)
        (stage / CHECKS).write_bytes(
            canonical({k: file_hash(stage / k) for k in sorted({*docs, WEIGHTS})})
        )
        _, fingerprint = validate(stage)
        if dest.exists():
            require(
                validate(dest)[1] == fingerprint, "version conflict, immutable package"
            )
        else:
            stage.rename(dest)
    print(policy["id"], fingerprint, provenance["lineage_confidence"], flush=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument(
        "--lock",
        type=Path,
        help="Reuse a frozen packaging snapshot for deterministic repacking",
    )
    parser.add_argument(
        "--domain",
        action="store_true",
        help="Write 1.1.0 with optional verified coverage",
    )
    args = parser.parse_args()
    lock = read_json(args.lock.read_bytes()) if args.lock else environment()
    for view in SOURCES:
        migrate(args.source, args.workspace, lock, view, domain=args.domain)
