"""AS-01 offline builder. Only publish a validated, self-contained directory."""

import argparse
import json
import os
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from core import transforms as tf
from tools.asset_pipeline import ROOT, block, check_report, run

HERE = Path(__file__).resolve().parent
SAMPLE = ROOT / "assets/as01/bracket.stl"


def save(path, value):
    path.write_text(
        json.dumps(value, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def mesh(data, name, collision, prim):
    points = np.array(data["vertices"])
    faces = np.array(data["faces"])
    t = points[faces]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)

    def vectors(v):
        return "[" + ", ".join(str(tuple(map(float, p))) for p in v) + "]"

    api = ', "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"' if collision else ""
    extra = (
        'uniform token physics:approximation = "convexHull"\n        token visibility = "invisible"'
        if collision
        else ""
    )
    return f"""
    def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"{api}])
    {{
        float3[] extent = {vectors([points.min(0), points.max(0)])}
        int[] faceVertexCounts = {[3] * len(t)}
        int[] faceVertexIndices = {faces.flatten().tolist()}
        point3f[] points = {vectors(points)}
        normal3f[] normals = {vectors(np.repeat(n, 3, axis=0))} (interpolation = "faceVarying")
        uniform token subdivisionScheme = "none"
        rel material:binding = </{prim}/Material>
        {extra}
    }}
"""


def author(folder, src, *, payload_name="bracket"):
    if payload_name not in ("bracket", "payload"):
        raise ValueError("unsupported prop")
    prim = payload_name.title()
    creator = "WorldLab AS-01" if payload_name == "bracket" else "WorldLab AS-02"
    # Reuse the neutral material and official runtime payload from USD-002.
    m = src["mass"]
    size = tuple(np.ptp(src["visual"]["vertices"], axis=0).tolist())
    material = (
        (block.SOURCE / "block.usda")
        .read_text()
        .split('    def Material "Material"', 1)[1]
    )
    payload = (block.SOURCE / "runnables/physics/mujoco.usda").read_text()
    head, tail = payload.split('    over "Body"', 1)
    collision, mat = tail.split('    over "Material"', 1)
    prims = mesh(src["visual"], "Visual", False, prim)
    for i, h in enumerate(src["hulls"]):
        prims += mesh(h, f"Hull{i}", True, prim)
        head += f'    over "Hull{i}"' + collision
    layer = folder / "runnables/physics/mujoco.usda"
    layer.parent.mkdir(parents=True)
    layer.write_text(
        (head + '    over "Material"' + mat).replace("Block", prim), newline="\n"
    )
    stage = folder / f"{payload_name}.usda"
    stage.write_text(
        f"""#usda 1.0
(
    customLayerData = {{
        dictionary SimReady_Metadata = {{
            dictionary Variants = {{
                dictionary Physics = {{
                    dictionary MuJoCo = {{
                        string activateOption = "Enabled"
                        string prim = "/{prim}"
                        string variantSetName = "MuJoCo"
                    }}
                }}
            }}
            float3 asset_extents = {size}
            string asset_license = "See source provenance"
            string asset_name = "{payload_name}"
            string asset_type = "prop"
            string author = "WorldLab"
            string category = "{payload_name}"
            double mass = {m["mass"]}
            string qcode = "Q223557"
            int rigid_body_count = 1
            string source_file = "{payload_name}.usda"
            string usd_date_generated = "2026-12-22"
        }}
        string asset_name = "{payload_name}"
        string asset_type = "prop"
        string creator = "{creator}"
        string source_file = "{payload_name}.usda"
        string usd_date_generated = "2026-12-22"
    }}
    defaultPrim = "{prim}"
    kilogramsPerUnit = 1
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "{prim}" (
    prepend apiSchemas = ["SemanticsLabelsAPI:class", "SemanticsLabelsAPI:wikidata_qcode", "PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    variants = {{ string MuJoCo = "Disabled" }}
    prepend variantSets = "MuJoCo"
)
{{
    point3f physics:centerOfMass = {tuple(m["com"])}
    float3 physics:diagonalInertia = {tuple(m["diagonal"])}
    float physics:mass = {m["mass"]}
    quatf physics:principalAxes = {tuple(m["axes"])}
    bool physics:rigidBodyEnabled = 1
    token[] semantics:labels:class = ["{payload_name}"]
    token[] semantics:labels:wikidata_qcode = ["Q223557"]
{prims}
    def Material "Material"{material.replace("Block", prim)}""",
        newline="\n",
    )
    thumb = folder / f".thumbs/256x256/{payload_name}.usda.png"
    thumb.parent.mkdir(parents=True)
    im = Image.new("RGB", (256, 256), "#192537")
    draw = ImageDraw.Draw(im)
    v = np.array(src["visual"]["vertices"])
    yz = v[:, 1:] * [1, -1]
    xy = (yz - yz.min(0) - np.ptp(yz, axis=0) / 2) * 212 / max(size) + 128
    for face in src["visual"]["faces"]:
        draw.polygon([tuple(p) for p in xy[face]], fill="#ffc233")
    im.save(thumb)
    return stage


def validate(folder, src):
    stage = author(folder, src)
    data = read_validated(folder, src, stage)
    data["provenance"] = {
        k: src[k]
        for k in (
            "coacd",
            "unit",
            "settings",
            "source_sha256",
            "mass",
            "plane_budget_m",
        )
    }
    data["provenance"].update(
        density_source="experimental",
        contact_source="USD-002 synthetic interface",
        template_hashes=block.hashes(block.SOURCE),
    )
    save(folder / "asset.json", data)
    return data


def read_validated(folder, src, stage):
    for key in ("author", "validation"):
        exe = ROOT / f".tools/usd-{key}/Scripts/python.exe"
        run(
            [
                exe,
                "-I",
                ROOT / "tools/usd/check_pins.py",
                ROOT / f"tools/usd/{key}.lock",
            ],
            folder / f"{key}_pins.log",
        )
        run(
            [exe, "-I", HERE / "usd.py", stage, key, folder / f"{key}.json"],
            folder / f"{key}.log",
        )
    if digest(folder / "author.json") != digest(folder / "validation.json"):
        raise ValueError("USD readback differs")
    report = folder / "simready.json"
    run(
        [
            ROOT / ".tools/usd-validation/Scripts/simready-validate.exe",
            "--profile",
            block.PROFILE,
            "--version",
            block.VERSION,
            "--output",
            report,
            stage,
        ],
        folder / "simready.log",
    )
    check_report(report)
    data = json.loads((folder / "validation.json").read_bytes())
    for a, b in zip(
        [src["visual"], *src["hulls"]], [data["visual"], *data["hulls"]], strict=True
    ):
        if (
            not np.array_equal(np.float32(a["vertices"]), b["vertices"])
            or a["faces"] != b["faces"]
        ):
            raise ValueError("USD mesh changed")
    m = src["mass"]
    R = tf.rotation(tf.from_mj_quat(data["axes"]))
    if (
        abs(data["mass"] / m["mass"] - 1) > 1e-6
        or np.linalg.norm(np.subtract(m["com"], data["com"])) > 1e-8
        or np.linalg.norm((R * data["diagonal"]) @ R.T - m["tensor"])
        > 1e-6 * np.linalg.norm(m["tensor"])
    ):
        raise ValueError("mass readback")
    return data


def build(source, unit, density, folder):
    folder = folder.resolve()
    if folder.exists():
        raise FileExistsError(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=folder.name + ".staging-", dir=folder.parent))
    print("staging", stage, flush=True)
    if source.suffix.lower() != ".stl":
        raise ValueError("STL required")
    shutil.copyfile(source, stage / "source.stl")
    exe = ROOT / ".tools/as01/Scripts/python.exe"
    run(
        [exe, "-I", ROOT / "tools/usd/check_pins.py", HERE / "geometry.lock"],
        stage / "pins.log",
    )
    run(
        [
            exe,
            "-I",
            HERE / "geometry.py",
            stage / "source.stl",
            stage / "geometry.json",
            "--density",
            str(density),
            "--unit",
            unit,
        ],
        stage / "coacd.log",
        timeout=300,
    )
    src = json.loads((stage / "geometry.json").read_bytes())
    data = validate(stage, src)
    if digest(source) != src["source_sha256"]:
        raise ValueError("source changed")
    save(
        stage / "checksums.json",
        {
            p.relative_to(stage).as_posix(): digest(p)
            for p in stage.rglob("*")
            if p.is_file() and p.suffix not in (".log",) and p.name != "simready.json"
        },
    )
    os.rename(stage, folder)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--unit", choices=["mm", "m"], required=True)
    p.add_argument("--density", type=float, required=True)
    args = p.parse_args()
    build(**vars(args))
