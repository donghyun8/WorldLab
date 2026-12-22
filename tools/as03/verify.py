"""AS-03A instrumentation run, approach through the end of the hold window."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from physics.grasp import closing_command
from physics.omx import FINGERS, scene, target
from sdk.grasp_balance import sample
from sdk.manipulator import Manipulator, trajectory
from tools.as01.build import digest, save


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def delta_deg(a, b):
    cosine = (np.trace(a @ b.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def configure(path, frame):
    cfg = scene(package=path, grasp=frame)
    if path:
        cfg["omx"]["squeeze_rad"] = 0.008
    return Manipulator(cfg)


def fk_errors(r, plan):
    """Check actual wrist pose against the drawing, independently of Grasp.tcp()."""
    d = mj.MjData(r.model)
    result = {}
    for phase, goal in (("align", False), ("lower", True)):
        _, q, grip = next(x for x in reversed(plan) if x[0] == phase)
        d.qpos[r.qadr] = np.r_[q, grip, -grip]
        mj.mj_forward(r.model, d)
        tcp = d.body("end_effector_link")
        sign = 1 if goal else -1
        yaw = sign * r.p["yaw_rad"]
        y_axis = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        frame = r.cfg.get("rigid_payload", {}).get("frame")
        local_y = {"positive_wall": 0.017, "negative_wall": -0.017}.get(frame, 0.0)
        height = 0.024 if local_y else r.obj["size_m"][2] / 2
        nominal = target(r.p, goal, height) + local_y * y_axis
        result[phase] = float(np.linalg.norm(nominal - tcp.xpos))
        require(result[phase] < 1e-6, "TCP target")
        if frame:
            require(
                np.linalg.norm(y_axis - tcp.xmat.reshape(3, 3)[:, 1]) < 1e-8,
                "closing axis",
            )
    return result


def phase_metrics(rows, support):
    """Keep brief lift-off events distinct from the P1-B 50 mm lift."""
    start = next(i for i, row in enumerate(rows) if row["phase"] == "close") - 1
    lift = next(i for i, row in enumerate(rows) if row["phase"] == "lift")
    begin = rows[start]

    def motion(window, reference, relative=False):
        pos, rot = (
            ("relative", "relative_rotation") if relative else ("position", "rotation")
        )
        return {
            "max_mm": 1000
            * max(np.linalg.norm(row[pos] - reference[pos]) for row in window),
            "max_deg": max(delta_deg(row[rot], reference[rot]) for row in window),
        }

    def supported(i):
        return rows[i]["normal_N"][support] > 0

    off = next(
        (
            i
            for i in range(lift, len(rows))
            if not supported(i)
            and rows[i]["position"][2] > begin["position"][2]
            and rows[i]["v_com"][2] > 0
        ),
        None,
    )
    end = (
        next((i for i in range(off + 1, len(rows)) if supported(i)), len(rows))
        if off is not None
        else None
    )

    def dual(i):
        return all(rows[i]["normal_N"][k] > 0 for k in FINGERS)

    # A one-tick gap can be a rebound. Keep all gaps, then select the continuous
    # interval containing the first genuine 50 mm lift with both pads.
    windows = []
    i = lift
    while i < len(rows):
        if supported(i):
            i += 1
            continue
        lo = i
        while i < len(rows) and not supported(i):
            i += 1
        windows.append((lo, i))
    loss = next((i for i in range(lift, len(rows)) if not dual(i)), None)
    reached = next(
        (
            i
            for i in range(lift, len(rows))
            if not supported(i)
            and dual(i)
            and rows[i]["position"][2] - begin["position"][2] >= 0.05
        ),
        None,
    )
    lifted = None
    if reached is not None:
        lo, hi = next((lo, hi) for lo, hi in windows if lo <= reached < hi)
        while lo < reached and not dual(lo):
            lo += 1
        # Do not bridge an intervening loss of grasp.
        lo = next((i + 1 for i in range(reached - 1, lo - 1, -1) if not dual(i)), lo)
        hi = next((i for i in range(reached + 1, hi) if not dual(i)), hi)
        lifted = {
            "start": rows[lo]["tick"],
            "reached": rows[reached]["tick"],
            "end": rows[hi - 1]["tick"],
            **motion(rows[lo:hi], rows[lo], True),
        }
    return {
        "pre_lift": motion(rows[start:lift], begin),
        "unsupported_ticks_inclusive": [
            [rows[a]["tick"], rows[b - 1]["tick"]] for a, b in windows
        ],
        "first_air_tick": rows[off]["tick"] if off is not None else None,
        "first_recontact": rows[end]["tick"]
        if end is not None and end < len(rows)
        else None,
        "first_pad_loss": rows[loss]["tick"] if loss is not None else None,
        "post_lift_dual": lifted,
        "peak_height_mm": 1000
        * max(row["position"][2] - begin["position"][2] for row in rows[lift:]),
    }


def serialize(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value))


def run(r, out):
    out.mkdir()
    plan = list(trajectory(r))
    errors = fk_errors(r, plan)
    rows = []

    def log(world):
        rows.append(sample(world, phase))

    for phase, q, g in plan:
        if phase == "transport":
            break
        r.command(q, g)
        r.advance(log)
    with gzip.GzipFile(
        filename=str(out / "ticks.jsonl.gz"), mode="wb", mtime=0, compresslevel=1
    ) as stream:
        for row in rows:
            stream.write(
                (
                    json.dumps(
                        row, default=serialize, allow_nan=False, separators=(",", ":")
                    )
                    + "\n"
                ).encode()
            )
    save(out / "scene.json", r.cfg)
    report = {
        "timestep_ns": r.dt_ns,
        "ticks": len(rows),
        "fk_error_m": errors,
        "payload": r.payload,
        "kg": float(r.model.body_mass[r.payload_id]),
        "width_m": r.grasp.width,
        "grasp_y_m": r.grasp.center_y,
        "contact_angle_rad": closing_command(r, 0),
        "close_target_rad": next(g for p, _, g in plan if p == "grasp"),
        "pairs": r.model.npair,
        "solver": int(r.model.opt.solver),
        "tolerance": r.model.opt.tolerance,
        "noslip_iterations": r.model.opt.noslip_iterations,
        "hash": digest(out / "ticks.jsonl.gz"),
    }
    report.update(phase_metrics(rows, r.support))
    for name in ("force_residual", "moment_residual", "origin_residual"):
        report[name] = max(np.linalg.norm(h[name]) for h in rows)
    pads = [
        c
        for row in rows
        for c in row["contacts"]
        if c["other"] in FINGERS and c["eta"] is not None
    ]
    report["pad_contacts"] = len(pads)
    report["contact_sides"] = sorted(
        {c["side"] for row in rows for c in row["contacts"]}
    )
    report["max_eta"] = max(
        c["eta"] for row in rows for c in row["contacts"] if c["eta"] is not None
    )
    report["first_contact"] = {
        k: next((h["tick"] for h in rows if h["normal_N"][k] > 0), None)
        for k in FINGERS
    }
    report["phases"] = {}
    for name in ("close", "grasp", "lift", "hold"):
        phase_rows = [h for h in rows if h["phase"] == name]
        report["phases"][name] = {
            "dual_ticks": sum(
                all(h["normal_N"][k] > 0 for k in FINGERS) for h in phase_rows
            ),
            "ticks": len(phase_rows),
            "mean_normal_N": np.mean(
                [[h["normal_N"][k] for k in FINGERS] for h in phase_rows], axis=0
            ).tolist(),
            "mean_actuator_Nm": np.mean([h["torque_Nm"] for h in phase_rows]),
            "limit_fraction": np.mean([h["at_limit"] for h in phase_rows]),
        }
    save(out / "metrics.json", report)
    require(
        all(
            h["tick"] == i and h["time_ns"] == i * 1_000_000
            for i, h in enumerate(rows, 1)
        ),
        "timeline",
    )
    require(
        not any(
            h["normal_N"][k] > 0
            for h in rows
            if h["phase"] in ("ready", "approach", "align")
            for k in FINGERS
        ),
        "early pad contact",
    )
    require(report["phases"]["grasp"]["dual_ticks"] > 0, "no dual contact")
    require(
        report["force_residual"] <= 1e-6
        and max(report["moment_residual"], report["origin_residual"]) <= 1e-7,
        "wrench residual",
    )
    require(report["max_eta"] <= 1 + 1e-6, "contact cone")
    return report


def legacy(before, after):
    metrics = []
    for folder in (before, after):
        data = json.loads((folder / "results.json").read_bytes())
        for key, row in data.items():
            with gzip.open(folder / (key + ".jsonl.gz"), "rb") as f:
                f.readline()
                h = sha256()
                for count, line in enumerate(f, 1):
                    h.update(line)
                require(
                    count == row["ticks"] and h.hexdigest() == row["trajectory_sha256"],
                    "damaged " + key,
                )
        metrics.append(data)
    require(len(metrics[0]) == 23 and metrics[0] == metrics[1], "legacy drift")
    return {
        "equal": len(metrics[0]),
        "ticks": sum(v["ticks"] for v in metrics[0].values()),
    }


def main():
    p = argparse.ArgumentParser()
    for arg in ("bracket", "boxes", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--legacy", type=Path, nargs=2)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    summary = {}
    if args.legacy:
        summary["legacy"] = legacy(*args.legacy)
    cases = [
        ("G0", None, "center"),
        *((k, args.boxes / k, "center") for k in "ABC"),
        *((k, args.bracket, k) for k in ("positive_wall", "negative_wall")),
    ]
    for label, package, frame in cases:
        row = run(configure(package, frame), args.out / label)
        print(
            label,
            row["first_contact"],
            row["force_residual"],
            row["first_air_tick"],
            row["peak_height_mm"],
            flush=True,
        )
        summary[label] = row
    save(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
