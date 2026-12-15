"""Windowed Spike B capture of the reference boxes. See pytest for the full matrix."""
import argparse
from pathlib import Path
from uuid import uuid4

from core import scene
from core.ipc import connect
from physics.world import World
from sensors.camera import capture, request
from sensors.storage import prepare, commit

MANIFEST = Path(__file__).parent / "scenes" / "sensor.json"
SIZES = ((640, 480), (128, 128))
CLIPS = ((.05, 10.), (.2, 50.))
BUDGET = 16 * 1024**2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", choices=("mobile", "forward_plus"), default="forward_plus")
    parser.add_argument("--out", type=Path, default=Path("captures"))
    args = parser.parse_args()
    cfg = scene.load(MANIFEST)
    world = World(cfg)
    episode = uuid4().hex
    remaining = BUDGET
    print("Estimated bytes", prepare(args.out, sum(w*h for w, h in SIZES), 2, remaining))
    with connect(cfg, timeout=15, renderer=args.renderer) as link:
        for i, size in enumerate(SIZES):
            req = request(cfg, args.renderer, episode, size, CLIPS[0])
            images, meta = capture(link, world.observe(i), req)
            name = f"{episode}-{i}"
            _, used = commit(args.out, name, images, meta, remaining)
            remaining -= used
            print(args.out / name, meta["gpu"], meta["sensor"]["method"], size, used)


if __name__ == "__main__":
    main()
