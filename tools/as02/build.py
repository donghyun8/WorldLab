"""Compile the three A4 revisions atomically. Keep USD and geometry out of the runtime."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from physics.contact_policy import resolve
from physics.rigid_asset import load as load_product
from tools.as01.build import ROOT, author, digest, read_validated, run, save

HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "assets/as02"
REVISIONS = ("A", "B", "C")


def manifest(folder):
    return {
        p.relative_to(folder).as_posix(): digest(p)
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix != ".log"
        and p.name not in ("checksums.json", "simready.json")
    }


def load(folder):
    checks = json.loads((folder / "checksums.json").read_bytes())
    if checks != manifest(folder):
        raise ValueError("AS-02 checksum mismatch")
    data = load_product(folder)
    prov = data["provenance"]
    if (
        not data.get("surface")
        or prov["source_sha256"] != checks["source.stl"]
        or prov["contact_policy_sha256"] != digest(folder.parent / "contacts.json")
        or prov["design"] != json.loads((folder.parent / "revisions.json").read_bytes())
    ):
        raise ValueError("AS-02 changed source or policy")
    return data


def build(out):
    out = out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    working = Path(tempfile.mkdtemp(dir=out.parent, prefix=out.name + ".staging-"))
    print("staging", working, flush=True)
    for name in ("revisions.json", "contacts.json"):
        shutil.copyfile(SOURCE / name, working / name)
    table = json.loads((working / "contacts.json").read_bytes())
    spec = json.loads((working / "revisions.json").read_bytes())
    if set(spec["revisions"]) != set(REVISIONS):
        raise ValueError("wrong revisions")
    geo = ROOT / ".tools/as01/Scripts/python.exe"
    run(
        [
            geo,
            "-I",
            ROOT / "tools/usd/check_pins.py",
            HERE.parent / "as01/geometry.lock",
        ],
        working / "pins.log",
    )
    run([geo, "-I", HERE / "mass.py", working], working / "integration.log")
    for label in REVISIONS:
        path = working / label
        shutil.copyfile(working / "outer.stl", path / "source.stl")
        surface = spec["revisions"][label]["surface"]
        pair = resolve(table, surface, "WorkSurface")
        save(path / "interface.json", dict(pair, surface=surface))
        src = json.loads((path / "geometry.json").read_bytes())
        stage = author(path, src, payload_name="payload")
        run(
            [
                ROOT / ".tools/usd-author/Scripts/python.exe",
                "-I",
                HERE / "author.py",
                path,
            ],
            path / "material.log",
        )
        data = read_validated(path, src, stage)
        s, sy, t, r, ry = pair["values"]
        if (
            data["surface"] != surface
            or s != sy
            or r != ry
            or data["friction"] != [float(np.float32(s)), t, r]
        ):
            raise ValueError("USD isotropic material/readback mismatch")
        data.update(
            revision=label,
            provenance={
                "design": spec,
                "mass": src["mass"],
                "source_sha256": src["source_sha256"],
                "contact_policy_sha256": digest(working / "contacts.json"),
                "nominal_pair": pair,
            },
        )
        save(path / "asset.json", data)
        save(path / "checksums.json", manifest(path))
        load(path)
        print(label, digest(path / "checksums.json"), flush=True)
    os.rename(working, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    build(p.parse_args().out)
