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
from physics.grasp import Grasp, closing_command, pad_gap, tips
from physics.omx import FINGERS, LINKS, target
from physics.scene_compile import REST_M, UPRIGHT, compile_scene
from physics.scene_spec import canonical
from sdk.manipulator import Manipulator, home, trajectory

VERTICAL = np.sin(np.arccos(UPRIGHT))  # the same degree that an upright object may lean
SHIFTS = (0.0, 0.003, -0.003, 0.006, -0.006, 0.009, -0.009)  # m along the face
EDGE_M = 0.002  # keep the tool centre this far inside the face
OPENINGS = (0.52, 0.3, 0.15)  # rad, wide first
SQUEEZE = 0.008  # rad, what every registered squeeze grasp uses
CLEAR_M = 0.001  # between open fingers and the object
PRESS_M = 0.0005  # closed fingers may touch other parts this deep
LOW_M, DEEP_M, TOP_M = 0.015, 0.016, 0.006  # tool above the bench, below the top, least overlap
WIDE = ("hand does not span the width", "nothing between the fingers")
STATIC = ("no room for the fingers", "collision during the carried path")  # in the order they are met
HAND = LINKS[5:]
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


def held_at(R, base, axis, point, width, opened, name="", shift=0.0):
    """One grip from the middle between both pads and the closing direction, in the object frame."""
    heading = R @ axis
    yaw = float(np.arctan2(-heading[0], heading[1]))
    x, y, z = R @ point
    return {
        "yaw": yaw, "open_rad": opened, "name": name, "shift_m": shift, "point_m": point.tolist(),
        "axis": axis.tolist(),
        "grasp": {
            "rest_z": float(base), "width": width, "tcp_z": float(z),
            "center_x": float(np.cos(yaw) * x + np.sin(yaw) * y),
            "center_y": float(np.cos(yaw) * y - np.sin(yaw) * x),
        },
    }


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
        for shift, height, opened in product(SHIFTS, heights, OPENINGS):
            if abs(shift) > (b - a) / 2 - EDGE_M or height < LOW_M - 1e-9:
                continue
            point = (left + right) / 2 * axis + ((a + b) / 2 + shift) * along
            point = point + (height - base - R[2] @ point) / (R[2] @ up) * up
            yield held_at(R, base, axis, point, right - left, opened, name, shift)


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


def apply(p, obj, grip):
    """The arm still starts exactly where a policy starts on the same layout."""
    p.setdefault("home_open_rad", p["open_rad"])
    p.update(open_rad=grip["open_rad"], squeeze_rad=grip["squeeze_rad"],
             object_yaw_rad=[grip["yaw"], grip["goal_yaw"]])
    obj["grasp"] = dict(grip["grasp"], home=obj["grasp"].get("home") or obj["grasp"])


class Judge:
    """Reach and static clearance of one grip after another, on one layout."""

    def __init__(self, built, spec):
        self.task = task = spec["task"]
        row = next(r for r in spec["instances"] if r["id"] == task["target"])
        self.asset = registry.load(row["asset"]["id"], row["asset"]["version"])
        self.R = tf.rotation(row["root_pose"]["quat_xyzw"])
        self.position = np.array(row["root_pose"]["position_m"])
        self.robot = robot = Manipulator(compiled=built, scripted=False)
        self.top = target(dict(robot.p, radius_m=0.0), False, 0)[2]
        self.com = robot.data.body(robot.payload).xipos.copy()
        points = np.array(robot.obj["vertices_m"]) @ self.R.T + self.position
        if not supported(points, self.com, self.top):
            raise ValueError("target must lie still on the bench")
        frame = self.asset["grasp_frames"][task["grasp"]]
        self.squeeze = frame["close"]["rad"] if frame["close"]["mode"] == "squeeze" else SQUEEZE
        G = tf.rotation(task["goal_pose"]["quat_xyzw"])
        self.goal_yaw = float(np.arctan2(G[1, 0], G[0, 0]))
        # An upright object has a heading at the goal. The hand has to turn by the same amount.
        self.heading = None if tilted(spec) else float(np.arctan2(self.R[1, 0], self.R[0, 0]))
        self.clearance, self.closings = Clearance(robot), {}

    def grips(self):
        for grip in grips(self.asset, self.task["grasp"], self.R, self.position, self.top):
            yield self.bound(grip)

    def bound(self, grip):
        """The same grip with where it goes and how hard it closes."""
        goal = self.goal_yaw if self.heading is None else self.goal_yaw + grip["yaw"] - self.heading
        return dict(grip, goal_yaw=goal, squeeze_rad=self.squeeze)

    def describe(self, grip, why):
        """What a screen shows about one grip."""
        tool = self.position + self.R @ grip["point_m"]
        axis = self.R @ grip["axis"]
        return dict(
            wall=grip["name"], shift_m=grip["shift_m"], width_m=grip["grasp"]["width"], tool=tool,
            # The half turn that the wrist really takes, once it is known.
            yaw=grip["yaw"] if why else float(self.robot.wrist[1]), height_m=float(tool[2] - self.top),
            lever_m=float(np.linalg.norm((self.com - tool)[:2])),
            # Part of it along the face. It does not decide the turn alone, height and pad overlap count too.
            along_m=float(abs(np.cross(axis, self.com - tool)[2])), why=why, grip=request(grip))

    def refusal(self, grip):
        """Why this grip cannot be tried, None when nothing static speaks against it."""
        robot, clearance = self.robot, self.clearance
        apply(robot.p, robot.obj, grip)
        robot.grasp = Grasp.from_object(robot.obj)
        size = round(robot.grasp.width, 6), grip["open_rad"]
        if size not in self.closings:
            try:
                self.closings[size] = closing_command(robot, 0.0)
                closing_command(robot, self.squeeze)
            except ValueError:
                self.closings[size] = None
        closed = self.closings[size]
        if closed is None:
            return "hand does not span the width"
        try:
            robot.object_yaw, robot.wrist = robot.wrist_plan()
            at = robot.grasp.tcp(target(robot.p, False, robot.grasp.rest_z), grip["yaw"])
            at[1] += robot.p["approach_bias_m"]
            q = robot.ik(at, closing_yaw=robot.wrist[1])
            if not clearance.grips(q, grip["open_rad"], closed):
                return "no room for the fingers"
            return None if clearance.path(closed) else "collision during the carried path"
        except ValueError as error:  # out of reach
            return str(error)


def search(built, spec):
    """First grip that is reachable and clear. The error names how far the best one came."""
    judge, far = Judge(built, spec), None
    for grip in judge.grips():
        why = judge.refusal(grip)
        if why is None:
            return grip
        if why not in WIDE and (why in STATIC or far is None):
            far = why
    raise ValueError(far or "no vertical faces to hold")


def survey(spec):
    """Every place the script could take the target, for display. Nothing is simulated."""
    spec = canonical(spec)
    judge = Judge(compile_scene(spec, free=True), spec)
    rows, places = [], {}
    for grip in judge.grips():
        key = tuple(np.round([*grip["axis"], *grip["point_m"]], 6))
        row = places.get(key)
        if row and not row["why"]:
            continue  # a wider opening already fits here
        why = judge.refusal(grip) or ""
        if row is None:
            row = places[key] = dict(judge.describe(grip, why), id=len(rows) + 1)
            rows.append(row)
        elif not why or rank(why) > rank(row["why"]):
            row.update(judge.describe(grip, why))
    return dict(rows=rows, com=judge.com, hands={g: hand(judge.robot, g) for g in OPENINGS})


def rank(why):
    """How far a refused grip came."""
    return 0 if why in WIDE else 2 + STATIC.index(why) if why in STATIC else 1


def hand(robot, opened):
    """Gripper links around a tool at the origin that closes along world Y."""
    d = mj.MjData(robot.model)
    d.qpos[:] = robot.data.qpos
    q = robot.ik(home(robot.p, robot.grasp), closing_yaw=0.0)
    d.qpos[robot.qadr] = np.r_[q, opened, -opened]
    mj.mj_kinematics(robot.model, d)
    tool = d.body("end_effector_link").xpos
    return {n: tf.godot_pose(d.body(n).xpos - tool, tf.from_mj_quat(d.body(n).xquat)) for n in HAND}


def request(grip):
    """What identifies a grip on a given layout, in the object's own frame."""
    out = dict(wall=grip["name"], width_m=grip["grasp"]["width"], point_m=grip["point_m"],
               shift_m=grip["shift_m"], axis=grip["axis"], open_rad=grip["open_rad"])
    return dict(out, own=True) if grip.get("own") else out


# A grip that somebody placed by hand ------------------------------------------


class Fingers:
    """Where both fingers first touch the object, from the collision shapes of the compiled scene."""

    SPEED = 0.15  # m/rad, no point of a finger moves faster than this
    TOUCH_M = 1e-5
    SEEN_M = 0.005

    def __init__(self, judge):
        self.judge, r = judge, judge.robot
        self.m, self.d = m, _ = copy(r.model), mj.MjData(r.model)
        m.pair_margin[:] = self.SEEN_M
        self.d.qpos[:] = r.data.qpos
        self.joints = r.qadr[-2:]
        self.d.qpos[r.qadr[:5]] = r.ik(home(r.p, r.grasp), closing_yaw=0.0)
        mj.mj_kinematics(self.m, self.d)
        self.tool = self.d.body("end_effector_link").xpos.copy()
        self.names = [r.geom_entities[m.geom(i).name] for i in range(m.ngeom)]
        self.at = m.joint(r.payload).qposadr[0]

    def gap(self, opened):
        self.d.qpos[self.joints] = [opened, -opened]
        mj.mj_kinematics(self.m, self.d)
        return pad_gap(self.m, self.d)

    def far(self):
        """Distance of each finger to the object, or SEEN_M when it is farther than that."""
        mj.mj_comPos(self.m, self.d)
        mj.mj_collision(self.m, self.d)
        out = [self.SEEN_M, self.SEEN_M]
        for c in self.d.contact:
            pair = {self.names[c.geom1], self.names[c.geom2]}
            if self.judge.robot.payload in pair:
                for k, n in enumerate(FINGERS):
                    if n in pair:
                        out[k] = min(out[k], c.dist)
        return out

    def close(self, tool, yaw, opened):
        """Move the object under a resting hand and shut each finger until it touches.

        Returns how far the middle between both pads is off the tool, and their distance.
        """
        c, s = np.cos(yaw), np.sin(yaw)
        Z = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        q = np.array(tf.matrix_quat_xyzw(Z @ self.judge.R))
        self.d.qpos[self.at:self.at + 3] = self.tool + Z @ (self.judge.position - tool)
        self.d.qpos[self.at + 3:self.at + 7] = tf.to_mj_quat((q / np.linalg.norm(q)).tolist())
        angle, open_ = np.array([opened, opened]), [True, True]
        self.gap(opened)
        if min(self.far()) < CLEAR_M:
            raise ValueError("no room for the fingers")
        for _ in range(200):
            for k, gap in enumerate(self.far()):
                if open_[k]:
                    open_[k] = gap > self.TOUCH_M
                    angle[k] -= max(gap, 0.0) / self.SPEED if open_[k] else 0.0
            if not any(open_) or min(angle) <= 0:
                break
            self.d.qpos[self.joints] = [angle[0], -angle[1]]
            mj.mj_kinematics(self.m, self.d)
        if any(open_):
            raise ValueError("nothing between the fingers")
        a, b = tips(self.m, self.d)
        return float(a[:, 1].min() + b[:, 1].max()) / 2, float(a[:, 1].min() - b[:, 1].max())

    def settle(self, tool, yaw, opened):
        """Shift the tool along the closing line until both fingers touch together."""
        tool, u = np.array(tool, dtype=float), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        for _ in range(12):
            off, width = self.close(tool, yaw, opened)
            if abs(off) < 2 * self.TOUCH_M:
                return tool, width
            tool = tool + off * u
        raise ValueError("no room for the fingers")  # they never touch from both sides


class Placed:
    """Turns a spot on the target into a grip. Keeps the compiled layout between two questions."""

    def __init__(self, spec):
        spec = canonical(spec)
        self.judge = j = Judge(compile_scene(spec, free=True), spec)
        self.fingers = Fingers(j)
        self.solids = []  # outward planes n x <= d of every hull, in the world
        for hull in j.asset["hulls"]:
            v = np.array(hull["vertices"]) @ j.R.T + j.position
            t = v[np.array(hull["faces"])]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            n /= np.linalg.norm(n, axis=1)[:, None]
            n *= np.sign(np.einsum("ij,ij->i", n, t[:, 0] - v.mean(0)))[:, None]
            self.solids.append((n, np.einsum("ij,ij->i", n, t[:, 0])))

    def cuts(self, start, way):
        """Where a line runs inside each hull: entry, exit and the face it enters by."""
        out = []
        for n, d in self.solids:
            slope, room = n @ way, d - n @ start
            if (room[abs(slope) < 1e-9] < 0).any():
                continue
            into, away = slope < -1e-9, slope > 1e-9
            enter = np.where(into, room / np.where(into, slope, 1.0), -np.inf)
            leave = np.where(away, room / np.where(away, slope, 1.0), np.inf)
            if enter.max() < leave.min():
                out.append((float(enter.max()), float(leave.min()), n[int(enter.argmax())]))
        return sorted(out, key=lambda c: c[0])

    def struck(self, start, way, yaw=None):
        """The spot under the mouse as heading, height and distances from the CoM."""
        j, way = self.judge, np.asarray(way, dtype=float) / np.linalg.norm(way)
        cuts = [c for c in self.cuts(np.asarray(start, dtype=float), way) if c[0] > 0]
        if not cuts:
            return None
        point, normal = np.asarray(start) + cuts[0][0] * way, cuts[0][2]
        height = point[2] - j.top
        if np.hypot(*normal[:2]) > 0.5:  # a side: the fingers close against it
            yaw = np.arctan2(-normal[0], normal[1])
        else:
            a, b = self.parts(start, way)[0]
            height -= min(DEEP_M, max((b - a) * abs(way[2]) / 2, TOP_M))
            if yaw is None:
                yaw = next((g["yaw"] for g in j.grips()), 0.0)
        return self.around(point, yaw, max(height, LOW_M))

    def around(self, point, yaw, height):
        yaw = float((yaw + np.pi / 2) % np.pi - np.pi / 2)  # both fingers move, half a turn is the same
        way = np.asarray(point)[:2] - self.judge.com[:2]
        return dict(yaw=yaw, height_m=float(height), along_m=float(way @ [np.cos(yaw), np.sin(yaw)]),
                    across_m=float(way @ [-np.sin(yaw), np.cos(yaw)]))

    def parts(self, tool, u):
        """The same line through the whole object, hulls that touch count as one."""
        parts = []
        for a, b, _ in self.cuts(tool, u):
            if parts and a < parts[-1][1] + CLEAR_M:
                parts[-1][1] = max(b, parts[-1][1])
            else:
                parts.append([a, b])
        return parts

    def spans(self, tool, u):
        """What could lie between the fingers: the part at the tool, then everything on that line."""
        parts = self.parts(tool, u)
        if not parts:
            return [[0.0, 0.0]]  # a finger is wider than a line and may still meet something, closing it tells
        own = min(parts, key=lambda p: max(p[0], -p[1]))
        whole = [parts[0][0], parts[-1][1]]
        inside = max(own[0], -own[1]) < CLEAR_M
        return [own] if own == whole else [own, whole] if inside else [whole, own]

    def grip(self, want):
        """The first way to hold this spot that nothing static speaks against, else the best refusal."""
        j, yaw = self.judge, want["yaw"]
        w, u = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        tool = np.r_[j.com[:2], j.top + want["height_m"]] + want["along_m"] * w + want["across_m"] * u
        best = None
        for a, b in self.spans(tool, u):
            middle = tool + (a + b) / 2 * u
            for opened in OPENINGS:
                at, width, met = middle, b - a, False
                if width > self.fingers.gap(OPENINGS[0]):
                    why = WIDE[0]
                else:
                    try:
                        at, width = self.fingers.settle(middle, yaw, opened)
                        why, met = "", True
                    except ValueError as error:
                        why = str(error)
                grip = dict(j.bound(held_at(
                    j.R, j.position[2] - j.top, j.R.T @ u, j.R.T @ (at - j.position), float(width), opened)), own=True)
                why = why or j.refusal(grip) or ""
                # A refusal at a place that both fingers do reach says more than one before that.
                if best is None or not why or met > best[3]:
                    best = grip, why, at, met
                if not why or why not in STATIC:
                    break  # a smaller opening does not reach farther
            if not best[1]:
                break
        grip, why, at, _ = best
        return dict(j.describe(grip, why), id=0, want=self.around(at, yaw, want["height_m"]),
                    ends=[at + s * grip["grasp"]["width"] / 2 * u for s in (-1, 1)],
                    com=j.com, hand=hand(j.robot, grip["open_rad"]))


def used(cfg):
    """The grip that replaced the registered one in this compiled scene, if any."""
    world = cfg.get("world", {})
    return world.get("grip") or world.get("start", {}).get("grip")


def exactly(built, spec, wanted):
    """The one grip somebody asked for. It is never exchanged for another."""
    if wanted.get("own"):
        placed = Placed(spec)
        judge, fingers = placed.judge, placed.fingers
        axis, point = np.array(wanted["axis"], dtype=float), np.array(wanted["point_m"], dtype=float)
        if abs(np.linalg.norm(axis) - 1) > 1e-6 or abs(judge.R[2] @ axis) > 1e-6:
            raise ValueError("no such grip on this side")
        grip = dict(judge.bound(held_at(
            judge.R, judge.position[2] - judge.top, axis, point, wanted["width_m"], wanted["open_rad"])), own=True)
        off, width = fingers.close(judge.position + judge.R @ point, grip["yaw"], grip["open_rad"])
        if max(abs(off), abs(width - wanted["width_m"])) > 1e-4:
            raise ValueError("no such grip on this side")
        if why := judge.refusal(grip):
            raise ValueError(why)
        return grip
    judge = Judge(built, spec)
    want = np.r_[wanted["axis"], wanted["point_m"], wanted["open_rad"]]
    for grip in judge.grips():
        if np.allclose(np.r_[grip["axis"], grip["point_m"], grip["open_rad"]], want, rtol=0, atol=1e-6):
            why = judge.refusal(grip)
            if why:
                raise ValueError(why)
            return grip
    raise ValueError("no such grip on this side")


def plan(spec, grip=None):
    """Compiled scene with a grip for the side the target lies on now.

    Without a request the first grip in order is used and only a tilted target needs one.
    """
    spec = canonical(spec)
    lying = tilted(spec)
    if not lying and grip is None:
        raise ValueError("an upright target uses its registered grasp")
    built = compile_scene(spec, free=True)
    key = json.dumps([spec, grip], sort_keys=True)
    if key not in SEEN:
        try:
            found = exactly(built, spec, grip) if grip else search(built, spec)
        except ValueError as error:
            found = str(error)
        while len(SEEN) >= KEEP:
            SEEN.pop(next(iter(SEEN)), None)
        SEEN[key] = found
    grip = SEEN[key]
    if isinstance(grip, str):
        raise ValueError(grip)
    cfg = dict(built.cfg, omx=dict(built.cfg["omx"]), objects=[dict(o) for o in built.cfg["objects"]])
    apply(cfg["omx"], next(o for o in cfg["objects"] if o["id"] == spec["task"]["target"]), grip)
    world = cfg["world"] = dict(cfg["world"], aligned=True)
    if lying:
        world["start"] = dict(world["start"], grip=request(grip))
    else:
        world["grip"] = request(grip)
    return replace(built, cfg=cfg)
