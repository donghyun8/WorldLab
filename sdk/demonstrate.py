"""Demonstrators return a clean target and the command actually sent at this boundary."""

import numpy as np

from physics.omx import target
from sdk.manipulator import trajectory


class Expert:
    def __init__(self, env, perturb_m=0.0):
        self.r = r = env.r
        self.chunk = env.chunk
        self.plan = list(trajectory(r))
        if len(self.plan) % 5 or not 0 <= perturb_m <= r.obj["size_m"][0] / 2:
            raise ValueError("unsupported plan duration or approach disturbance")
        if perturb_m and "world" in r.cfg:
            raise ValueError("disturbances are defined for the P1-C block only")
        self.steps = len(self.plan) // 5
        self.offset = np.random.default_rng([env.seed_used, 1]).choice([-1, 1]) * perturb_m
        self.recovery = False
        self.perturb_m = perturb_m

    def __call__(self):
        r = self.r
        start = r.tick // r.control
        items = self.plan[start : start + 5]
        if not items:
            raise ValueError("expert exhausted")
        phase = items[-1][0]
        ref = np.array([np.r_[q, g] for _, q, g in items])
        sent = ref.copy()
        if self.offset and phase == "approach" and self.plan[start + 5][0] == "align":
            aim = target(r.p, False, 0.02)
            aim[1] += self.offset
            sent[:, :5] = r.ik(aim)
            self.recovery = True
            phase = "disturbance"
        elif self.recovery and phase == "align":
            # Use actual TCP and block coordinates to close half the remaining lateral gap.
            current = r.data.body("end_effector_link").xpos.copy()
            goal = r.data.body(r.payload).xpos
            last = self.plan[start + 5][0] != "align"
            current[:2] += (1.0 if last else 0.5) * (goal[:2] - current[:2])
            current[2] = target(r.p, False, 0.02)[2]
            ref[:, :5] = r.ik(current)
            sent = ref.copy()
            phase = "recovery"
            self.recovery = not last
        return (ref, sent, phase) if self.chunk else (ref[-1], sent[-1], phase)
