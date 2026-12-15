"""Column vectors, metres. R_A_from_B maps coordinates in B into A."""
import mujoco as mj
import numpy as np

B = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
C = np.diag([1., -1., -1.])
B.flags.writeable = C.flags.writeable = False


def world_to_godot(p):
    return B @ p


def godot_to_world(p):
    return B.T @ p


def engine_to_optical(p):
    return C @ p


def optical_to_engine(p):
    return C.T @ p


def to_mj_quat(quat_xyzw):
    x, y, z, w = quat_xyzw
    return (w, x, y, z)


def from_mj_quat(wxyz):
    w, x, y, z = wxyz
    return (x, y, z, w)


def rotation(quat_xyzw):
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, to_mj_quat(quat_xyzw))
    return matrix.reshape(3, 3)


def matrix_quat_xyzw(R):
    q = np.empty(4)
    mj.mju_mat2Quat(q, np.asarray(R).ravel())
    return from_mj_quat(q)


def rigid(R_A_from_B, position):
    T_A_from_B = np.eye(4)
    T_A_from_B[:3, :3] = R_A_from_B
    T_A_from_B[:3, 3] = position
    return T_A_from_B


def inverse(T_A_from_B):
    R = T_A_from_B[:3, :3].T
    return rigid(R, -R @ T_A_from_B[:3, 3])


def compose(T_A_from_B, T_B_from_C):
    return T_A_from_B @ T_B_from_C


def point(T_A_from_B, p_B):
    return (T_A_from_B @ np.append(p_B, 1.))[:3]


def preview_rotation(position_m, target_m):
    # Engine cameras look along local -Z, with local +Y up.
    back = np.subtract(position_m, target_m, dtype=float)
    right = np.cross([0., 0., 1.], back)
    if np.linalg.norm(right) == 0:
        raise ValueError("preview needs a nonvertical view direction")
    back /= np.linalg.norm(back)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(back, right), back))


def godot_pose(position_m, quat_xyzw, *, engine_camera=False):
    # Mesh local coordinates change basis too. Camera axes are already OpenGL.
    R = B @ rotation(quat_xyzw)
    if not engine_camera:
        R = R @ B.T
    return {"origin": world_to_godot(position_m).tolist(), "columns": R.T.tolist()}


def godot_size(shape, size_m):
    if shape == "box":
        return (abs(B) @ size_m).tolist()
    if shape == "plane":
        # Width and depth in Godot's XZ plane.
        return (abs(B) @ [*size_m, 0.])[[0, 2]].tolist()
    return size_m  # sphere radius, or cylinder radius and height


def godot_normal(face):
    axis = np.eye(3)["XYZ".index(face[1])]
    return world_to_godot(axis if face[0] == "+" else -axis).tolist()


def intrinsic(width, height, fov_y_rad):
    if min(width, height) <= 0 or not 0 < fov_y_rad < np.pi:
        raise ValueError("invalid pinhole")
    f = height / (2 * np.tan(fov_y_rad / 2))
    return np.array([[f, 0., width/2], [0., f, height/2], [0., 0., 1.]])


def optical_from_world(camera):
    T_world_from_engine = rigid(rotation(camera.quat_xyzw), camera.position_m)
    return compose(rigid(C, np.zeros(3)), inverse(T_world_from_engine))


def project(K, T_optical_from_world, points):
    xyz = np.asarray(points) @ T_optical_from_world[:3, :3].T + T_optical_from_world[:3, 3]
    if (xyz[..., 2] <= 0).any():
        raise ValueError("point behind pinhole")
    uvw = xyz @ K.T
    return uvw[..., :2] / uvw[..., 2:]


def unproject(K, T_optical_from_world, z):
    """Return world coordinates at pixel centres. Background is NaN."""
    v, u = np.indices(z.shape, dtype=float)
    rays = np.stack([u+.5, v+.5, np.ones_like(u)], axis=-1) @ np.linalg.inv(K).T
    T = inverse(T_optical_from_world)
    points = (rays * z[..., None]) @ T[:3, :3].T + T[:3, 3]
    points[z <= 0] = np.nan
    return points


def engine_ray_columns(K):
    """Columns of the camera-space direction field per continuous image coordinate."""
    return (C.T @ np.linalg.inv(K)).T.tolist()
