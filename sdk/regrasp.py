"""Where the script can hold an object that lies on another side.

Registered frames describe one orientation. Here opposite vertical faces are read from the
collision hulls as the object lies now. A grip is chosen by reach and static clearance only.
Whether it slips or topples is left to the real run, so that the failure can be seen.
"""

import json
from copy import copy
from dataclasses import dataclass, replace
from itertools import product

import mujoco as mj
import numpy as np

from core import transforms as tf
from physics import asset_registry as registry
from physics.grasp import Grasp
from physics.omx import FINGERS, LINKS, target
from physics.scene_compile import REST_M, UPRIGHT, compile_scene
from physics.scene_spec import canonical
from sdk.manipulator import Manipulator, trajectory

VERTICAL = np.sin(np.arccos(UPRIGHT))  # the same degree that an upright object may lean
SHIFTS = (0.0, 0.003, -0.003, 0.006, -0.006, 0.009, -0.009)  # m along the face
EDGE_M = 0.002  # keep the tool centre this far inside the face
OPENINGS = (0.52, 0.3, 0.15)  # rad, wide first
SQUEEZE = 0.008  # rad, what every registered squeeze grasp uses
CLEAR_M = 0.001  # between open fingers and the object
PRESS_M = 0.0005  # closed fingers may touch other parts this deep
LOW_M, DEEP_M, TOP_M = 0.015, 0.016, 0.006  # tool above the bench, below the top, least overlap
SEEN = {}  # layout text to its grip, so a run does not search again
KEEP = 32


@dataclass(frozen=True)
class Lying(Grasp):
    """A grip whose closing line does not pass through the object's origin."""

    center_x: float = 0.0
    home: dict | None = None  # registered frame, which alone decides where the arm starts

    def tcp(self, origin, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return origin + np.array([
            c * self.center_x - s * self.center_y, s * self.center_x + c * self.center_y, self.tcp_z])


def tilted(spec):
    """The target's own up axis is more than a degree off."""
    task = spec["task"]
    row = task and next(r for r in spec["instances"] if r["id"] == task["target"])
    return bool(row and tf.rotation(row["root_pose"]["quat_xyzw"])[2, 2] < UPRIGHT)


def supported(points, com, top):
    """Lying on the bench by itself: the CoM is above the area between its lowest points."""
    if abs(points[:, 2].min() - top) > REST_M:
        return False
    way = points[points[:, 2] < points[:, 2].min() + REST_M, :2] - com[:2]
    angles = np.sort(np.arctan2(way[:, 1], way[:, 0]))
    return len(angles) > 2 and np.diff(angles, append=angles[0] + 2 * np.pi).max() < np.pi


def faces(asset, chosen, R):
    """Opposite vertical faces of each hull. The chosen wall first, then other registered ones."""
    com = np.array(asset["inertial"]["com_m"])
    walls = {k: f["faces_y_m"] for k, f in asset["grasp_frames"].items()}
    out = []
    for i, hull in enumerate(asset["hulls"]):
        v, tri = np.array(hull["vertices"]), np.array(hull["faces"])
        n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
        n /= np.linalg.norm(n, axis=1)[:, None]
        n *= np.sign(np.einsum("ij,ij->i", n, v[tri[:, 0]] - v.mean(0)))[:, None]  # outward
        for axis in np.unique(n.round(6), axis=0):
            if tuple(axis) < tuple(-axis) or abs(R[2] @ axis) > VERTICAL:
                continue
            sides = [v[np.unique(tri[n @ (s * axis) > 1 - 1e-6])] for s in (-1, 1)]
            if not all(len(s) for s in sides):
                continue
            up = R[2] - (R[2] @ axis) * axis
            up /= np.linalg.norm(up)
            along = np.cross(up, axis)
            # Shared rectangle of both faces, in the object frame.
            box = [(max(s.min() for s in p), min(s.max() for s in p))
                   for p in ([s @ along for s in sides], [s @ up for s in sides])]
            if any(hi - lo < 2 * EDGE_M for lo, hi in box):
                continue
            left, right = (float((s @ axis).mean()) for s in sides)
            name = next((k for k, y in walls.items() if abs(axis[1]) > 1 - 1e-6
                         and np.allclose(sorted(np.array([left, right]) * axis[1]), y, atol=1e-6)), "")
            # Near the CoM first: from the middle between the faces to the closest point they share.
            gaps = [max(lo - com @ way, com @ way - hi, 0.0) for (lo, hi), way in zip(box, (along, up), strict=True)]
            off = float(np.linalg.norm([*gaps, (left + right) / 2 - com @ axis]))
            rank = 0 if name == chosen else 1 if name else 2
            out.append((rank, round(off, 6), i, name, axis, along, up, box, left, right))
    return sorted(out, key=lambda f: f[:3])


def grips(asset, chosen, R, position, top):
    """Candidate grips in a fixed order: face, shift along it, height, opening."""
    base = position[2] - top
    for _, _, _, name, axis, along, up, box, left, right in faces(asset, chosen, R):
        (a, b), (low, high) = box
        # Heights above the bench of the shared rectangle.
        low, high = low * (R[2] @ up) + base, high * (R[2] @ up) + base
        middle = max((low + high) / 2, LOW_M)
        heights = dict.fromkeys(
            round(min(h, high - TOP_M), 6) for h in (max(middle, high - DEEP_M), middle, LOW_M))
        heading = R @ axis
        yaw = float(np.arctan2(-heading[0], heading[1]))
        for shift, height, opened in product(SHIFTS, heights, OPENINGS):
            if abs(shift) > (b - a) / 2 - EDGE_M or height < LOW_M - 1e-9:
                continue
            point = (left + right) / 2 * axis + ((a + b) / 2 + shift) * along
            point = point + (height - base - R[2] @ point) / (R[2] @ up) * up
            x, y, z = R @ point
            yield {
                "yaw": yaw, "open_rad": opened, "name": name, "shift_m": shift, "point_m": point.tolist(),
                "grasp": {
                    "rest_z": float(base), "width": right - left, "tcp_z": float(z),
                    "center_x": float(np.cos(yaw) * x + np.sin(yaw) * y),
                    "center_y": float(np.cos(yaw) * y - np.sin(yaw) * x),
                },
            }


class Clearance:
    """Poses only. The object is carried along rigidly and nothing is ever simulated."""

    def __init__(self, robot):
        self.r = robot
        self.m = m = copy(robot.model)
        self.d = mj.MjData(m)
        self.d.qpos[:] = robot.data.qpos
        self.names = [robot.geom_entities[m.geom(i).name] for i in range(m.ngeom)]
        m.pair_margin[:] = CLEAR_M
        self.at = m.joint(robot.payload).qposadr[0]
        self.start = self.d.qpos[self.at:self.at + 7].copy()

    def tool(self):
        b = self.d.body("end_effector_link")
        return b.xpos.copy(), b.xmat.reshape(3, 3).copy()

    def arm(self, q, grip):
        self.d.qpos[self.r.qadr] = np.r_[q, grip, -grip]
        mj.mj_kinematics(self.m, self.d)

    def hold(self, q, grip):
        """Remember how the object lies in the hand."""
        self.d.qpos[self.at:self.at + 7] = self.start
        self.arm(q, grip)
        p, R = self.tool()
        self.place = R.T @ (self.start[:3] - p), R.T @ tf.rotation(tf.from_mj_quat(self.start[3:]))

    def carry(self):
        p, R = self.tool()
        self.d.qpos[self.at:self.at + 3] = p + R @ self.place[0]
        q = np.array(tf.matrix_quat_xyzw(R @ self.place[1]))
        self.d.qpos[self.at + 3:self.at + 7] = tf.to_mj_quat((q / np.linalg.norm(q)).tolist())

    def hits(self, held):
        """What touches the robot or the object and should not."""
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)
        mj.mj_collision(self.m, self.d)
        payload, bench = self.r.payload, self.r.support
        for c in self.d.contact:
            pair = {self.names[c.geom1], self.names[c.geom2]}
            if payload in pair and pair.intersection(LINKS):
                if c.dist > (-PRESS_M if held and pair.intersection(FINGERS) else CLEAR_M):
                    continue
            elif pair == {payload, bench} or c.dist > 0 or not pair & {payload, *LINKS}:
                continue
            return True
        return False

    def grips(self, q, opened, closed):
        """Room for the open fingers, then nothing but the chosen faces between them."""
        self.d.qpos[self.at:self.at + 7] = self.start
        self.arm(q, opened)
        if self.hits(False):
            return False
        self.hold(q, closed)
        return not self.hits(True)

    def path(self, closed):
        """The whole scripted motion, every 50 ms and at the end of each phase."""
        self.d.qpos[self.at:self.at + 7] = self.start
        steps = list(trajectory(self.r))
        for i, (phase, q, grip) in enumerate(steps):
            if i % 5 != 4 and i + 1 < len(steps) and steps[i + 1][0] == phase:
                continue
            held = phase in ("grasp", "lift", "hold", "transport", "arrive", "lower")
            if phase in ("close", "release"):
                continue  # between two poses that are both checked
            self.arm(q, closed if held else grip)
            if held:
                self.carry()
            if self.hits(held):
                return False
        return True


def apply(p, obj, grip, goal_yaw, squeeze):
    """The arm still starts exactly where a policy starts on the same layout."""
    p.setdefault("home_open_rad", p["open_rad"])
    p.update(open_rad=grip["open_rad"], squeeze_rad=squeeze, object_yaw_rad=[grip["yaw"], goal_yaw])
    obj["grasp"] = dict(grip["grasp"], home=obj["grasp"].get("home") or obj["grasp"])


def search(built, spec):
    """First grip that is reachable and clear. The error names how far the best one came."""
    from physics.grasp import closing_command

    task = spec["task"]
    row = next(r for r in spec["instances"] if r["id"] == task["target"])
    asset = registry.load(row["asset"]["id"], row["asset"]["version"])
    R, position = tf.rotation(row["root_pose"]["quat_xyzw"]), np.array(row["root_pose"]["position_m"])
    robot = Manipulator(compiled=built, scripted=False)
    top = target(dict(robot.p, radius_m=0.0), False, 0)[2]
    body = robot.data.body(robot.payload)
    if not supported(np.array(robot.obj["vertices_m"]) @ R.T + position, body.xipos, top):
        raise ValueError("target must lie still on the bench")
    frame = asset["grasp_frames"][task["grasp"]]
    squeeze = frame["close"]["rad"] if frame["close"]["mode"] == "squeeze" else SQUEEZE
    G = tf.rotation(task["goal_pose"]["quat_xyzw"])
    goal_yaw = float(np.arctan2(G[1, 0], G[0, 0]))
    clearance, far, closings = Clearance(robot), None, {}
    for grip in grips(asset, task["grasp"], R, position, top):
        apply(robot.p, robot.obj, grip, goal_yaw, squeeze)
        robot.grasp = Grasp.from_object(robot.obj)
        try:
            size = round(robot.grasp.width, 6), grip["open_rad"]
            if size not in closings:
                try:
                    closings[size] = closing_command(robot, 0.0)
                    closing_command(robot, squeeze)
                except ValueError:
                    closings[size] = None  # the hand does not span this width
            if closings[size] is None:
                continue
            robot.object_yaw, robot.wrist = robot.wrist_plan()
            low = robot.grasp.rest_z
            at = robot.grasp.tcp(target(robot.p, False, low), grip["yaw"])
            at[1] += robot.p["approach_bias_m"]
            q = robot.ik(at, closing_yaw=robot.wrist[1])
            if not clearance.grips(q, grip["open_rad"], closings[size]):
                far = ValueError("no room for the fingers")
                continue
            if clearance.path(closings[size]):
                return dict(grip, goal_yaw=goal_yaw, squeeze_rad=squeeze)
            far = ValueError("collision during the carried path")
        except ValueError as error:  # out of reach
            far = far or error
    raise far or ValueError("no vertical faces to hold")


def plan(spec):
    """Compiled scene with a grip for the side the target lies on now."""
    spec = canonical(spec)
    if not tilted(spec):
        raise ValueError("an upright target uses its registered grasp")
    built = compile_scene(spec, free=True)
    key = json.dumps(spec, sort_keys=True)
    if key not in SEEN:
        try:
            found = search(built, spec)
        except ValueError as error:
            found = str(error)
        while len(SEEN) >= KEEP:
            SEEN.pop(next(iter(SEEN)), None)
        SEEN[key] = found
    grip = SEEN[key]
    if isinstance(grip, str):
        raise ValueError(grip)
    cfg = dict(built.cfg, omx=dict(built.cfg["omx"]), objects=[dict(o) for o in built.cfg["objects"]])
    obj = next(o for o in cfg["objects"] if o["id"] == spec["task"]["target"])
    apply(cfg["omx"], obj, grip, grip["goal_yaw"], grip["squeeze_rad"])
    cfg["world"] = dict(cfg["world"], start=dict(cfg["world"]["start"], grip={
        "wall": grip["name"], "width_m": grip["grasp"]["width"], "point_m": grip["point_m"],
        "shift_m": grip["shift_m"]}))
    return replace(built, cfg=cfg)
