"""AS-02 P1–P6. Use a fresh output directory, keeping failed traces."""

import argparse
import json
from pathlib import Path

from tools.as01.build import check_report, digest, save
from tools.as02.build import REVISIONS, load
from tools.as02.dynamics import flight, mass_metrics, model, require, slide
from tools.as02.sensor import sensors


def validate(root):
    assets = {}
    for label in REVISIONS:
        folder = root / label
        a = load(folder)
        check_report(folder / "simready.json")
        require(
            digest(folder / "author.json") == digest(folder / "validation.json"),
            "reader disagreement",
        )
        require(
            a["revision"] == label
            and a["surface"] == ("low_friction_coating" if label == "C" else "polymer"),
            "identity",
        )
        if assets:
            require(
                all(
                    a[k] == assets["A"][k]
                    for k in ("visual", "hulls", "contact", "color")
                ),
                "geometry or solver mismatch",
            )
        assets[label] = a
    return assets, json.loads((root / "contacts.json").read_bytes())


def verify(root, out):
    assets, policy = validate(root)
    out.mkdir(parents=True)
    results = {"packages": {k: digest(root / k / "checksums.json") for k in assets}}
    mass = results["mass"] = {}
    flights = results["flight"] = {}
    slides = results["slide"] = {}
    for k, a in assets.items():
        flights[k] = {}
        for us in (1000, 500):
            m, _, xml = model(a, policy, us / 1e6)
            mass[k] = mass_metrics(a, m)
            (out / f"{k}-{us}.xml").write_text(xml)
            for mode in ("fall", "impact"):
                stem = f"{mode}-{us}"
                flights[k][stem] = flight(
                    m, k, out / f"{k}-{stem}.jsonl", mode == "impact"
                )
        require(
            flights[k]["impact-500"]["max_rad"] < flights[k]["impact-1000"]["max_rad"],
            "rotation convergence",
        )
        slides[k] = slide(a, policy, out / k)
        slides[k + "-pad"] = slide(a, policy, out / (k + "-pad"), role="GripperPad")
        print(k, slides[k]["dx_mm"], "mm", flush=True)
    for us in (1000, 500):
        a, b, c = [flights[k][f"impact-{us}"] for k in REVISIONS]
        require(
            abs(a["x_shift_m"] / b["x_shift_m"] - 10 / 3) < 1e-6
            and abs(b["x_shift_m"] - c["x_shift_m"]) < 1e-6
            and abs(c["angle_rad"] - b["angle_rad"]) > 1e-3,
            "impulse response",
        )
    require(
        flights["C"]["impact-500"]["max_com_m"]
        < flights["C"]["impact-1000"]["max_com_m"],
        "eccentric CoM convergence",
    )
    slides["B-low"] = slide(assets["B"], policy, out / "B-low", "low_friction_coating")
    slides["C-high"] = slide(assets["C"], policy, out / "C-high", "polymer")
    for k, row in slides.items():
        delta = abs(row["dx_mm"] - row["expected_mm"])
        require(
            row["active_ticks"] > 0
            and row["warnings"] == 0
            and (delta <= 3 if row["expected_mm"] else delta < 1),
            "incline " + k,
        )
    results["sensors"] = sensors(
        assets,
        policy,
        out / "sensors",
        {k: v["impact-1000"]["end"] for k, v in flights.items()},
    )
    save(out / "summary.json", results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("package", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    verify(args.package, args.out)
    if args.compare:

        def hashes(path):
            return {
                f.relative_to(path): digest(f) for f in path.rglob("*") if f.is_file()
            }

        require(hashes(args.out) == hashes(args.compare), "repeatability mismatch")
    print("AS-02 PASS")
