"""Can the fingers hold the weight at all? Forces and moments of one known object, world SI.

The support factor is the largest multiple of the weight that the present contacts could balance
without leaving their friction cones. Below 1 no distribution of friction holds the object as it
lies. Above 1 one exists, which does not promise that the real contacts find or keep it.
"""

import numpy as np

from sdk.grasp_balance import payload_contacts

MOST = 10.0  # larger factors are reported as this
CLOSE = 0.01  # unbalanced part that still counts as balanced, relative to the weight
ARM_M = 0.02  # turns moments into forces of the same size


def fingers(r):
    """Loaded finger contacts of the target, and its weight."""
    from physics.omx import FINGERS

    body = r.payload_id
    hits = [h for h in payload_contacts(r.model, r.data, body) if h["other"] in FINGERS and h["eta"] is not None]
    return dict(
        com=r.data.xipos[body].copy(), weight=r.model.body_mass[body] * r.model.opt.gravity,
        point=np.array([h["p"] for h in hits]).reshape(-1, 3), normal=np.array([h["normal"] for h in hits]).reshape(-1, 3),
        mu=np.array([h["mu"] for h in hits]).reshape(-1, 5), load=np.array([h["local_on_geom2"][0] for h in hits]),
        finger=np.array([FINGERS.index(h["other"]) for h in hits], dtype=int),
        force=sum((h["force"] for h in hits), np.zeros(3)),
        moment=sum((np.cross(h["p"] - r.data.xipos[body], h["force"]) + h["torsion"] + h["rolling"] for h in hits),
                   np.zeros(3)),
    )


def wrenches(c):
    """Columns that turn (normal, five friction parts over mu) of each contact into force and moment at the CoM."""
    out = []
    for p, n, mu in zip(c["point"], c["normal"], c["mu"], strict=True):
        a = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        a /= np.linalg.norm(a)
        b, arm, none = np.cross(n, a), p - c["com"], np.zeros(3)
        for f, m in ((n, none), (a * mu[0], none), (b * mu[1], none), (none, n * mu[2]), (none, a * mu[3]),
                     (none, b * mu[4])):
            out.append(np.r_[f, (np.cross(arm, f) + m) / ARM_M])
    return np.array(out).T


def into_cone(v):
    """Closest point with |friction| <= normal, for every row."""
    n, u = v[:, 0], v[:, 1:]
    size = np.linalg.norm(u, axis=1)
    out = v.copy()
    out[size <= -n] = 0
    k = size > abs(n)
    half = (n[k] + size[k]) / 2
    out[k, 0], out[k, 1:] = half, u[k] * (half / size[k])[:, None]
    return out


def search(c, steps=1000, still=1e-4):
    """Support factor of one instant as a generator, so that a window can spread the work over frames.

    The fingers together keep the total normal force they have now. How contacts share it follows
    from the balance, as it does in the hand.
    """
    if len(set(c["finger"].tolist())) < 2:
        return 0.0
    n, unit = len(c["load"]), np.linalg.norm(c["weight"])
    A = np.r_[wrenches(c), np.tile([[1.0, 0, 0, 0, 0, 0]], n)]
    H, step = A.T @ A, 1 / np.linalg.norm(A, 2) ** 2

    def balanced(factor):
        goal = np.r_[-factor * c["weight"], np.zeros(3), c["load"].sum()]
        x = y = np.c_[c["load"], np.zeros((n, 5))]
        t, g = 1.0, A.T @ goal
        for i in range(steps):
            z = into_cone(y - step * (H @ y.ravel() - g).reshape(n, 6))
            if i % 25 == 24:
                if np.linalg.norm(A @ z.ravel() - goal) < CLOSE * unit:
                    return True
                if np.linalg.norm(z - x) + np.linalg.norm(z - y) < still * unit:
                    return False  # it has stopped somewhere out of balance
                yield
            if ((y - z) * (z - x)).sum() > 0:
                t = 1.0  # restart when the momentum points the wrong way
            u = (1 + np.sqrt(1 + 4 * t * t)) / 2
            y, x, t = z + (t - 1) / u * (z - x), z, u
        return False

    low, high = 0.0, 1.0
    if (yield from balanced(1.0)):
        low, high = 1.0, MOST
        if (yield from balanced(MOST)):
            return MOST
    while high - low > 0.05 * max(low, 0.4):
        middle = (low + high) / 2
        low, high = (middle, high) if (yield from balanced(middle)) else (low, middle)
    return low


def finish(work):
    """The answer of a search, whatever is left of it."""
    while True:
        try:
            next(work)
        except StopIteration as done:
            return done.value


def support(c):
    return finish(search(c))
