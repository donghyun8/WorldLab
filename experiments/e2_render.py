"""P1-E.2 evaluation only. Never change the physics configuration for colour shifts."""

from contextlib import contextmanager

from core.ipc import connect
from sdk.paired_camera import CAMERAS, pair_request, visual_scene
from sensors.camera import capture

COLORS = {"yellow": "ffc233", "blue": "99d2ff", "gray": "cccccc"}


def scene_for(env, color):
    scene = visual_scene(env)
    if env.r.obj["color"] != COLORS["yellow"]:
        raise ValueError("unexpected default albedo")
    return dict(
        scene,
        objects=[
            dict(o, color=COLORS[color]) if o["id"] == "block" else o
            for o in scene["objects"]
        ],
    )


@contextmanager
def worker(env, color="yellow", audit=False):
    scene = scene_for(env, color)
    with connect(scene, renderer="forward_plus", worker=True, timeout=30) as link:

        def begin():
            current = scene_for(env, color)
            if dict(current, scene_revision=scene["scene_revision"]) != scene:
                raise ValueError("worker reuse requires identical scene")
            uid = env.uid
            if link.serial:
                link.reset(env.r.observe("wrist"))
            req = pair_request(current, uid, audit)

            def read():
                if env.uid != uid:
                    raise ValueError("stale worker")
                a, b = (env.r.observe(k) for k in CAMERAS)
                return capture(link, a, req, second=b)

            return read

        yield begin, link
