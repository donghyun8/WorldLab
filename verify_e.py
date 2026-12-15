"""Closed-form reference from serialized joint angles, independent of engine FK."""
import math
import numpy as np
from physics.control import marker


def require(ok, message):
    if not ok:
        raise ValueError(message)


def yaw(a):
    c,s = math.cos(a),math.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])


def check(robot, state, meta, arrays):
    q1,q2 = state["q"]
    base = np.array(robot["base_m"])
    a,b = yaw(q1), yaw(q1+q2)
    elbow = base + a @ robot["links"][1]["offset"]
    tip = elbow + b @ robot["tip_m"]
    err = 0.
    for pose, xyz, theta in zip([*state["links"],state["ee"]],[base,elbow,tip],[q1,q1+q2,q1+q2]):
        quat = np.array([0,0,math.sin(theta/2), math.cos(theta/2)])
        err = max(err,np.linalg.norm(xyz-pose["position_m"]),
                  min(np.linalg.norm(quat-sign*np.array(pose["quat_xyzw"])) for sign in (1,-1)))
    require(err < 1e-10, "FK mismatch")
    camera = robot["cameras"][meta["tag"]["camera_id"]]
    r = a if camera["parent"] == "upper" else np.eye(3)
    center = base + r @ camera["offset"]
    optical = np.array([[0,-1,0],[-1,0,0],[0,0,-1]]) @ r.T
    expected = np.eye(4)
    expected[:3,:3], expected[:3,3] = optical, -optical @ center
    extrinsic = abs(expected-meta["T_optical_from_world"]).max()
    require(extrinsic < 1e-10, "extrinsic mismatch")
    # Verify actual engine transforms, including massless covers.
    basis = np.array([[0,-1,0],[0,0,1],[-1,0,0]])
    poses = meta["poses"]
    def engine_err(name, origin, axes):
        return max(np.max(abs(basis@origin-poses[name]["origin"])),
                   np.max(abs((basis@axes).T-poses[name]["columns"])))
    node = engine_err("camera",center,optical.T@np.diag([1,-1,-1]))
    for p in robot["parts"]:
        if p["parent"] != "base":
            origin,axes = (base,a) if p["parent"] == "upper" else (elbow,b)
            node = max(node,engine_err(p["id"],origin+axes@p["offset"],axes@basis.T))
    require(node < 1e-6, "Godot transform mismatch")
    rgb = arrays["rgb"]
    h,w = rgb.shape[:2]
    f = h/(2*math.tan(math.radians(camera["fov_deg"])/2))
    require(np.allclose(meta["K"],[[f,0,w/2],[0,f,h/2],[0,0,1]],atol=1e-10,rtol=0),"K")
    x,y,z = optical @ (tip-center)
    uv = np.array([w/2+f*x/z,h/2+f*y/z])
    continuous = np.linalg.norm(uv-meta["sensor"]["tip_uv"])
    observed,mask = marker(rgb)
    raster = np.linalg.norm(uv-observed)
    require(continuous < .5 and raster < .5, f"projection {continuous=} {raster=} {uv=} {observed=}")
    if "instance_id" in arrays:
        require(np.array_equal(arrays["instance_id"]==meta["instances"]["target"],mask), "marker ID")
        # The two satellites break rotational symmetry. Check their projected centres.
        for p in robot["parts"]:
            if p["id"] in ("indexA","indexB"):
                u,v,d = optical @ (elbow+b@p["offset"]-center)
                col,row = int(w/2+f*u/d),int(h/2+f*v/d)
                require(arrays["instance_id"][row,col] == p["instance_id"],"satellite misalignment")
    return dict(fk=err,extrinsic=extrinsic,node=node,continuous=continuous,raster=raster,
                observed=observed.tolist(),expected=uv.tolist())
