"""Post-hoc simulator GT metrics. Never fed to the controller."""
import numpy as np

from physics.omx import FINGERS, target


def state(r,phase):
    s = r.observe()
    b = s.bodies[-1]
    tcp = r.data.body("end_effector_link")
    R = tcp.xmat.reshape(3,3)
    obj = r.data.body(r.payload)
    hits = r.contact_state()
    return dict(tick=r.tick,time_ns=s.time_ns,phase=phase,q=s.joints,dq=s.rates,command=s.commanded,
        ctrl=s.applied,torque=s.torque,opening=r.opening(),tcp=s.tcp.position_m,tcp_xyzw=s.tcp.quat_xyzw,
        xyz=b.pose.position_m,xyzw=b.pose.quat_xyzw,velocity=b.qvel,contacts=hits,
        relative=(R.T@(obj.xpos-tcp.xpos)).tolist(),rotation=(R.T@obj.xmat.reshape(3,3)).tolist(),
        iterations=int(max(r.data.solver_niter)))


def measure(r,rows):
    p = r.p
    base = p["base_m"][2]
    height = r.grasp.rest_z
    goal = target(p,True,height)
    phases = np.array([a["phase"] for a in rows])
    hold = phases=="hold"
    move = np.isin(phases,["transport","arrive"])
    rest = phases=="rest"
    xyz = np.array([a["xyz"] for a in rows])
    v = np.array([a["velocity"][:3] for a in rows])
    depth = np.zeros(len(rows))
    support = np.zeros(len(rows),bool)
    force = np.zeros((len(rows),2))
    tangent = np.zeros_like(force)
    points = np.zeros(len(rows),int)
    for i,a in enumerate(rows):
        for c in a["contacts"]:
            pair = (c["a"],c["b"])
            if r.payload not in pair:
                continue
            if r.support in pair:
                support[i] = True
            for j,name in enumerate(FINGERS):
                if name in pair:
                    force[i,j] += c["normal_N"]
                    tangent[i,j] += np.linalg.norm(c["tangent_on_b_N"])
                    points[i] += 1
                    depth[i] = max(depth[i],-c["distance_m"])
    rel = np.array([a["relative"] for a in rows])[hold]
    rot = np.array([a["rotation"] for a in rows])[hold]
    drift = np.linalg.norm(rel-rel[0],axis=1).max()
    angle = np.degrees(np.arccos(np.clip((np.trace(rot@rot[0].T,axis1=1,axis2=2)-1)/2,-1,1))).max()
    z = xyz[:,2]-base-height
    err = np.linalg.norm(xyz[:,:2]-goal[:2],axis=1)
    dual = (force>0).all(axis=1)
    checks = dict(grasp=dual[phases=="grasp"].any(),lift=z[hold].min()>=.05,
        hold=dual[hold].all() and drift<=.005 and angle<=10 and not support[hold].any(),
        transport=not support[move].any() and dual[move].all() and err[move][-1]<=.015,
        release=not points[rest].any() and support[rest].all() and rows[-1]["opening"]>r.grasp.width,
        settle=err[-1]<=.015 and abs(z[-1])<=.002 and np.linalg.norm(v[-1])<=.005)
    failed = [k for k,vv in checks.items() if not vv]
    mass = r.model.body_mass[r.payload_id]
    # A scalar upper bound for the historical metric only. Explicit pairs
    # already contain the resolved coefficients, including experiment overrides.
    pads = {i for i,bid in enumerate(r.model.geom_bodyid) if r.model.body(bid).name in FINGERS}
    mu = next((r.model.pair_friction[i,0] for i,(a,b) in
               enumerate(zip(r.model.pair_geom1,r.model.pair_geom2,strict=True))
               if (a in pads and r.model.geom_bodyid[b]==r.payload_id)
               or (b in pads and r.model.geom_bodyid[a]==r.payload_id)), r.obj["friction"][0])
    return dict(success=not failed,failed=failed,peak_lift_mm=float(max(z)*1000),min_hold_mm=z[hold].min()*1000,
        slip_mm=drift*1000,rotation_deg=angle,final_error_mm=err[-1]*1000,
        peak_depth_mm=depth.max()*1000,hold_depth_mm=depth[hold].max()*1000,
        hold_N=force[hold].mean(axis=0).tolist(),hold_tangent_N=tangent[hold].mean(axis=0).tolist(),
        hold_capacity_N=float(mu*force[hold].sum(axis=1).mean()),weight_N=mass*np.linalg.norm(r.model.opt.gravity),
        points=int(max(points)),max_iterations=max(a["iterations"] for a in rows),
        final_speed=np.linalg.norm(v[-1]),final_z_error_mm=z[-1]*1000,
        peak_speed=np.linalg.norm(v,axis=1).max(),
        peak_acceleration=np.linalg.norm(np.diff(v,axis=0),axis=1).max()/(rows[0]["time_ns"]*1e-9))
