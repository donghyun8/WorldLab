"""Full trajectory visibility measured from rendered ID masks, never from projections."""

import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from experiments.d3 import TEST
from sdk.demonstrate import Expert
from sdk.paired_camera import CAMERAS, GOAL, paired_camera
from sdk.pick import PickEnv, Reset


def measure(root, prev, seed):
    dest = root / "visibility" / f"{seed}.json"
    if dest.exists():
        return json.loads(dest.read_bytes())
    cfg = Reset(**json.loads((root / "profile.json").read_bytes()))
    rows = []
    with (
        PickEnv(profile=cfg, privileged=True) as env,
        np.load(prev / "B" / f"{seed}.npz") as ref,
    ):
        obs, _ = env.reset(seed=seed)
        expert = Expert(env)
        commands = ref["expert_commands"]
        block = ref["expert_xyz"]
        q = ref["expert_q"]
        with paired_camera(env, audit=True) as read:
            t = 0
            while True:
                start = perf_counter()
                pair = read()
                elapsed = (perf_counter() - start) * 1000
                for cam, (arrays, meta) in pair.items():
                    tag = meta["tag"]
                    if (
                        tag["simulation_tick"] != str(t * 50)
                        or tag["camera_id"] != cam
                        or tag["episode_id"] != env.uid
                    ):
                        raise ValueError("observation alignment")
                    labels = arrays["instance_id"]
                    counts = {
                        k: int(np.count_nonzero(labels == meta["instances"][k]))
                        for k in (GOAL, "block")
                    }
                    rows.append(
                        dict(
                            seed=seed,
                            step=t,
                            phase=expert.plan[t * 5][0] if t < expert.steps else "rest",
                            camera=cam,
                            **counts,
                            ms=elapsed,
                            worker=meta["sensor"]["pid"],
                            request=tag["request_id"],
                            vram=meta["sensor"]["vram_bytes"],
                        )
                    )
                    if seed == TEST[0] and t in (0, 26, 60, 78, 94, 110, 120, 132):
                        path = root / "visibility" / f"{seed}-{t}-{cam}"
                        Image.fromarray(arrays["rgb"]).save(path.with_suffix(".png"))
                        Image.fromarray(labels).save(str(path) + "-id.png")
                if env.done:
                    break
                a = expert()[1]
                np.testing.assert_array_equal(a, commands[t])
                obs, reward, *_ = env.step(a)
                np.testing.assert_array_equal(obs["state"][:7], q[t])
                np.testing.assert_array_equal(env.r.data.body("block").xpos, block[t])
                t += 1
        if not reward or t != len(commands):
            raise ValueError("expert divergence")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(dest)
    return rows


def report(rows):
    stages = {
        "all": None,
        "before_transport": (
            "ready",
            "approach",
            "align",
            "close",
            "grasp",
            "lift",
            "hold",
        ),
        "descending": ("approach", "lower"),
        "carry": ("hold", "transport", "arrive"),
        "release": ("release", "retreat", "rest"),
    }
    out = []
    for cam in CAMERAS:
        for stage, keep in stages.items():
            group = [
                r
                for r in rows
                if r["camera"] == cam and (keep is None or r["phase"] in keep)
            ]
            for key in (GOAL, "block"):
                values = np.array([r[key] for r in group])
                out.append(
                    dict(
                        camera=cam,
                        stage=stage,
                        object=key,
                        n=len(group),
                        minimum=int(values.min()),
                        p5=float(np.percentile(values, 5)),
                        median=float(np.median(values)),
                        zero_frames=int((values == 0).sum()),
                        zero_seeds=sorted({r["seed"] for r in group if r[key] == 0}),
                    )
                )
    return out


def run(root, prev):
    folder = root / "visibility"
    folder.mkdir(exist_ok=True)
    all_rows = []
    for seed in TEST:
        rows = measure(root, prev, seed)
        for i in range(0, len(rows), 2):
            a, b = rows[i : i + 2]
            if (a["camera"], b["camera"]) != CAMERAS or any(
                a[k] != b[k] for k in ("seed", "step", "request", "worker")
            ):
                raise ValueError("bad pair")
        all_rows += rows
        print(seed, len(rows) // 2, flush=True)
    with (root / "pixels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)
    summary = report(all_rows)
    (root / "visibility.json").write_text(json.dumps(summary, indent=2))
    print("complete", len(all_rows), flush=True)
    if any(
        r["zero_frames"]
        for r in summary
        if r["camera"] == "preview"
        and r["stage"] in ("before_transport", "descending")
        and r["object"] == GOAL
    ):
        raise ValueError("fixed marker disappears")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
