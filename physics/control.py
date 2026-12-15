"""Synchronous policies. No camera pose, simulator or labels enter image control."""
import numpy as np


def marker(rgb):
    red, green, blue = rgb.transpose(2,0,1)
    mask = (red > 245) & (green < 10) & (blue > 245)
    v,u = np.nonzero(mask)
    if not len(u):
        raise ValueError("marker lost")
    return np.array([u.mean()+.5, v.mean()+.5]), mask


def state_control(i, q, dq):
    # Alternate the shoulder direction while loading the elbow differently.
    target = np.array([[-.91,1.22], [.16,.54], [-.79,.61], [-.26,1.44]][(i//25)%4])
    return target + .12*(target-q) - .008*np.array(dq)


class Vision:
    def __init__(self, home):
        self.command = np.array(home, dtype=float)

    def __call__(self, i, rgb):
        h,w = rgb.shape[:2]
        uv,_ = marker(rgb)
        goal = np.array([[-.16,-.045],[.17,.035],[-.12,.055],[.12,-.07]][(i//50)%4])
        delta = (uv-[w/2,h/2])/h - goal
        # Integrate in image space. Compensate shoulder yaw as elbow folds.
        bend = -.68*delta[1]
        self.command += [.32*delta[0]-.45*bend, bend]
        self.command = np.clip(self.command, [-1.25,.42],[.5,1.84])
        return self.command.copy(), np.linalg.norm(delta)*h
