"""Run a windowed, lockstep pose preview. No observation images are captured."""
import argparse

from core import scene
from core.ipc import connect
from physics.world import World


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default=scene.DEFAULT)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--steps", type=int, default=5, help="physics ticks per displayed update")
    args = parser.parse_args()
    if args.frames < 1 or args.steps < 1:
        parser.error("frames and steps must be positive")
    config = scene.load(args.scene)
    world = World(config)
    with connect(config) as link:
        for index in range(args.frames):
            snap = world.observe(args.steps if index else 0)
            reply = link.apply(snap)
            if index == 0:
                print(reply["gpu"], list(reply["nodes"]))
        print(f"{args.frames} acknowledged poses, tick={snap.simulation_tick}, time_ns={snap.time_ns}")


if __name__ == "__main__":
    main()
