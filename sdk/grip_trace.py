"""How an object settles in the hand. Read-only measurements of one scripted run.

Everything is seen from the hand: the reference is the object's pose relative to the tool just
before the fingers close. Displacement is that of the CoM. Eta is the combined friction cone
usage of AS-03A, 1.0 at the slip threshold. It is not a safety margin, slow creep stays below.
"""

from time import perf_counter

import mujoco as mj
import numpy as np

from core import transforms as tf
from physics.omx import FINGERS
from sdk.equilibrium import MOST, fingers, finish, search
from sdk.grasp_balance import cone_usage

PARTS = {"close": "close", "grasp": "close", "lift": "lift", "hold": "hold"}
ORDER = ("close", "lift", "hold")
ROW = 50  # ticks per point of the graph, forces are still read at every tick


class GripTrace:
    def __init__(self, r, plan):
        self.phases = [PARTS.get(p[0]) for p in plan]
        steps = [i for i, p in enumerate(self.phases) if p]
        self.begin, self.end = steps[0] * r.control, (steps[-1] + 1) * r.control
        self.open = next(i for i, p in enumerate(plan) if p[0] == "release") * r.control
        # Last tick of each part, counted from the start of closing.
        self.marks = {k: (max(i for i, p in enumerate(self.phases) if p == k) + 1) * r.control - self.begin
                      for k in ORDER}
        m = r.model
        self.own = set(np.flatnonzero(m.geom_bodyid == r.payload_id).tolist())
        self.pads = {g for n in FINGERS for g in np.flatnonzero(m.geom_bodyid == m.body(n).id).tolist()}
        self.wrench = np.zeros(6)
        self.rows, self.contacts, self.reference, self.pinned = [], [], None, None
        self.normal = {k: [] for k in ORDER}  # total of both fingers, N, every tick
        self.eta = dict.fromkeys(ORDER)
        self.window = None
        self.forces, self.factor, self.work = {}, {}, {}  # just before the lift and at the end of holding
        self.fewest = None  # loaded finger contacts while carried

    def relative(self, r):
        """CoM and orientation of the object as the hand sees them."""
        tool, obj = r.data.body("end_effector_link"), r.data.body(r.payload)
        R = tool.xmat.reshape(3, 3).T
        return R @ (obj.xipos - tool.xpos), R @ obj.xmat.reshape(3, 3)

    def drift(self, r):
        (p, R), (p0, R0) = self.relative(r), self.reference
        turn = np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1))
        return float(np.linalg.norm(p - p0)) * 1000, float(np.degrees(turn))

    def pads_now(self, r):
        """Finger contacts that carry load: point, eta and normal force."""
        out = []
        for i, c in enumerate(r.data.contact):
            a, b = int(c.geom[0]), int(c.geom[1])
            if not (a in self.own and b in self.pads or b in self.own and a in self.pads) or c.efc_address < 0:
                continue
            mj.mj_contactForce(r.model, r.data, i, self.wrench)
            eta = cone_usage(self.wrench, c.friction)
            if eta is not None:
                out.append((c.pos.copy(), eta, float(self.wrench[0])))
        return out

    def __call__(self, r):
        """After every physics tick, once the forces of that tick are known."""
        if r.tick == self.begin:
            self.reference = self.relative(r)
            # Two poses of the same instant, so the screen can fix the reference to the hand.
            self.pinned = {n: tf.godot_pose(r.data.body(b).xpos, tf.from_mj_quat(r.data.body(b).xquat))
                           for n, b in (("hand", "link5"), ("object", r.payload))}
        if not self.begin < r.tick <= self.end or self.reference is None:
            if r.tick > self.end:
                self.contacts = []
            return
        part = self.phases[(r.tick - 1) // r.control]
        self.contacts = hits = self.pads_now(r)
        self.normal[part].append(sum(h[2] for h in hits))
        if part != "close":
            self.fewest = len(hits) if self.fewest is None else min(self.fewest, len(hits))
        for key, end in (("before", "close"), ("hold", "hold")):
            if r.tick - self.begin == self.marks[end]:
                self.forces[key] = fingers(r)
        top = max((h[1] for h in hits), default=None)
        if top is not None:
            self.eta[part] = max(top, self.eta[part] or 0.0)
            self.window = max(top, self.window or 0.0)
        if (r.tick - self.begin) % ROW == 0 or r.tick == self.end:
            self.rows.append((r.tick - self.begin, *self.drift(r), self.window))
            self.window = None

    def at(self, part):
        """Displacement and turn at the end of one part, None before it is over."""
        return next((row[1:3] for row in self.rows if row[0] == self.marks[part]), None)

    def weigh(self, budget_s=None):
        """Work on the support factors, for one slice of time or until they are known. True if one was found."""
        start, before = perf_counter(), len(self.factor)
        for key, forces in self.forces.items():
            if key in self.factor:
                continue
            work = self.work.setdefault(key, search(forces))
            if budget_s is None:
                self.factor[key] = finish(work)
                continue
            while perf_counter() - start < budget_s:
                try:
                    next(work)
                except StopIteration as done:
                    self.factor[key] = done.value
                    break
        return len(self.factor) > before

    def balance(self):
        """Weight, grip and moments of the known object. A small rest force alone is no proof of a grasp."""
        out = dict(fewest_contacts=self.fewest)
        for key, c in self.forces.items():
            load, weight = c["load"].sum(), np.linalg.norm(c["weight"])
            middle = c["load"] @ c["point"] / load if load else c["com"]
            out[key] = dict(
                support=self.factor.get(key), capped=self.factor.get(key) == MOST, contacts=len(c["load"]),
                weight_N=float(weight), normal_N=float(load), up_N=float(-c["force"] @ c["weight"] / weight),
                weight_moment_Nm=float(np.linalg.norm(np.cross(c["com"] - middle, c["weight"]))),
                rest_force_N=float(np.linalg.norm(c["force"] + c["weight"])),
                rest_moment_Nm=float(np.linalg.norm(c["moment"])),
            )
        return out

    def summary(self):
        force = [n for k in ORDER for n in self.normal[k]]
        carried = [self.eta[k] for k in ("lift", "hold") if self.eta[k] is not None]
        return dict(
            ends={k: self.at(k) for k in ORDER}, max_normal_N=max(force, default=None),
            hold_normal_N=float(np.mean(self.normal["hold"])) if self.normal["hold"] else None,
            max_eta=max(carried, default=None), hold_eta=self.eta["hold"], balance=self.balance(),
        )
