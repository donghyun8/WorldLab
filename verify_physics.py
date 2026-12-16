"""Independent contact rigs and analytical checks, criteria in docs/P1_PLAN.md."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from physics.materials import physical_scene
from physics.world import World

G = 9.81
THETA = np.deg2rad(15)
DURATIONS = dict(fall=.2,rest=1.5,flat_low=.8,flat_high=.8,slope_low=.5,slope_high=.5,
                 stack=3.,impact=.5)


def rig(case,ms,solver):
    cfg = physical_scene()
    cfg["timestep_ns"] = int(ms*1e6)
    cfg["physics"]["solver"] = solver
    slope = case.startswith("slope")
    slide = slope or case.startswith("flat")
    alpha = THETA if slope else 0.
    normal = np.array([np.sin(alpha),0,np.cos(alpha)])
    tangent = np.array([np.cos(alpha),0,-np.sin(alpha)])
    q = [0,np.sin(alpha/2),0,np.cos(alpha/2)]
    mat = dict(id="floor",role="Static Collision",shape="box",size_m=[4,2,.1],
               position_m=list(-.05*normal),quat_xyzw=q)
    cfg["objects"] = [] if case in ("fall","impact") else [mat]
    if case=="impact":
        cfg["gravity_m_s2"] = [0]*3
    mu = .1 if case.endswith("low") else .6
    height = .04 if slide else .16
    if case=="stack":
        heights = [.09,.27,.46]
    elif case=="impact":
        heights = [0.,0.]
    else:
        heights = [height/2+(0 if slide else .2)]
    for i,z in enumerate(heights):
        p = z*normal if case!="impact" else np.array([-.18+i*.36,0,0])
        cfg["objects"].append(dict(id="box"+str(i),role="Interactive",shape="box",
            size_m=[.16,.16,height],mass_kg=.12,position_m=p.tolist(),quat_xyzw=q,
            omega_local_rad_s=[0]*3,friction=[mu,.002,.0001]))
    return cfg,tangent,mu


def simulate(world,case,n):
    d,m = world.data,world.model
    if case=="impact":
        d.qvel[0],d.qvel[6] = .7,-.3
    if case.startswith("flat"):
        d.qvel[0] = .5
    mj.mj_forward(m,d)
    rows = np.empty((n+1,6+m.nq+m.nv))
    force = np.zeros(6)
    for k in range(n+1):
        if k:
            mj.mj_step(m,d)
            mj.mj_forward(m,d)
        mj.mj_energyPos(m,d)
        mj.mj_energyVel(m,d)
        depth = fz = 0.
        for j,c in enumerate(d.contact):
            depth = max(depth,-c.dist)
            mj.mj_contactForce(m,d,j,force)
            # Force on box0 for floor load and on box1 for impact.
            sign = 1 if m.geom(int(c.geom[1])).name==world.names[-1] else -1
            if m.geom(world.names[-1]).id in c.geom:
                fz += sign*(c.frame.reshape(3,3).T@force[:3])[2]
        rows[k,:6] = (k,d.time,d.ncon,depth,fz,d.energy.sum())
        rows[k,6:6+m.nq] = d.qpos
        rows[k,6+m.nq:] = d.qvel
    if any(d.warning.number) or not np.isfinite(rows).all() or max(abs(rows[:,1]-rows[:,0]*m.opt.timestep))>1e-10:
        raise ArithmeticError("invalid trajectory")
    return rows


def experiment(out,case,ms,solver):
    cfg,axis,mu = rig(case,ms,solver)
    world = World(cfg)
    dt = ms/1000
    n = round(DURATIONS[case]/dt)
    rows = simulate(world,case,n)
    world.reset()
    repeat = simulate(world,case,n)
    tick,t,count,depth,support,energy = rows[:,:6].T
    xyzq = rows[:,6:6+world.model.nq].reshape(n+1,-1,7)
    vel = rows[:,6+world.model.nq:].reshape(n+1,-1,6)
    p = xyzq[:,:,:3]
    z = p[:,0,2]
    v = vel[:,0,:3]
    speed = np.linalg.norm(vel[:,:,:3],axis=2).max(axis=1)
    end = t>=t[-1]-.5
    peak,final = max(depth),depth[-1]
    hits = np.flatnonzero(count)
    metrics = dict(max_depth_m=peak,end_depth_m=final,max_contacts=max(count),
                   reset_identical=rows.tobytes()==repeat.tobytes(),initial_J=energy[0],end_J=energy[-1])
    checks = dict(replay=metrics["reset_identical"])
    header = ["tick","time_s","contacts","depth_m","last_body_Fz_N","total_J"]
    for labels in ("x y z qw qx qy qz","vx vy vz wx wy wz"):
        header.extend(a+str(i) for i in range(len(world.names)) for a in labels.split())
    if case=="fall":
        dz = max(abs(z-(.28-G*t*t/2)))
        dv = max(abs(v[:,2]+G*t))
        metrics.update(error_m=dz,error_m_s=dv)
        checks.update(free=not len(hits),z=dz<=G*.2*dt/2+1e-10,v=dv<=1e-10)
        rows = np.column_stack([rows,.28-G*t*t/2,-G*t])
        header += ["analytic_z","analytic_vz"]
    elif case=="rest":
        first = t[hits[0]]
        settled = (np.flatnonzero(speed>=.001)[-1]+1)*dt
        drift = np.linalg.norm(np.ptp(p[end,0],axis=0))
        load_error = max(abs(support[end]/(.12*G)-1))
        metrics.update(first_s=first,analytic_s=np.sqrt(.4/G),settle_s=settled,rest_z=z[-1],
                       drift_m=drift,peak_N=max(support),rest_N=support[-1],
                       load_rel_error=load_error,max_rest_speed=max(speed[end]))
        checks.update(hit=abs(first-np.sqrt(.4/G))<=2*dt,depth=peak<=.01 and final<=.0005,
                      rest=drift<.0001 and max(speed[end])<.0001,force=load_error<.01,settle=settled-first<=1)
    elif case.startswith(("slope","flat")):
        travel = (p[:,0]-p[0,0])@axis
        tangent_v = v@axis
        if case.startswith("flat"):
            theo = .5**2/(2*mu*G)
            ref_v = np.maximum(.5-mu*G*t,0)
            ref_x = (.25-ref_v**2)/(2*mu*G)
            checks.update(stop=speed[-1]<.01,distance=abs(travel[-1]-theo)<=.01)
        else:
            acc = G*max(np.sin(THETA)-mu*np.cos(THETA),0)
            ref_v,ref_x = acc*t,acc*t*t/2
            if mu>np.tan(THETA):
                checks["stick"] = max(abs(travel))<.002
            else:
                checks["slide"] = travel[-1]>.1 and abs(tangent_v[-1]/ref_v[-1]-1)<=.1
        metrics.update(mu=mu,travel=travel[-1],reference_m=ref_x[-1],v=tangent_v[-1],reference_v=ref_v[-1])
        rows = np.column_stack([rows,travel,tangent_v,ref_x,ref_v])
        header += ["s","ds","analytic_s","analytic_ds"]
    elif case=="stack":
        tilt = np.degrees(2*np.arccos(np.clip(abs(xyzq[:,:,3]),0,1))).max()
        shift = np.linalg.norm(p[:,:,:2],axis=2).max()
        metrics.update(tilt_deg=tilt,shift_m=shift,top_z=p[-1,-1,2],speed=speed[-1],range_J=np.ptp(energy[end]))
        checks.update(pose=tilt<2 and shift<.005 and min(np.diff(p[-1,:,2]))>.1595,
                      depth=peak<.01 and final<.0005 and count[-1]>0,rest=speed[-1]<.001,
                      energy=np.ptp(energy[end])<1e-4 and energy[-1]<=energy[0]+1e-5)
    else:
        momentum = .12*vel[:,:,:3].sum(axis=1)
        err = np.linalg.norm(momentum-[.048,0,0],axis=1).max()
        a,b = vel[-1,:,0]
        metrics.update(v0=a,v1=b,momentum_error=err)
        checks.update(contact=len(hits)>0 and b-a>-.001,depth=peak<.01,momentum=err<1e-9,
                      energy=energy[-1]<=energy[0]*1.01)
    name = f"{case}_{solver}_{ms}"
    (out/(name+".json")).write_text(json.dumps(cfg))
    np.savetxt(out/(name+".csv"),rows,header=",".join(header),delimiter=",",comments="")
    return dict(**metrics,failed=[k for k,v in checks.items() if not v])


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    results = {}
    for solver in ("Newton","CG"):
        for case in DURATIONS:
            a,b,c = data = [experiment(out,case,ms,solver) for ms in (2,1,.5)]
            limits = dict(rest_z=.0001,travel=.002,top_z=.0005,v0=.01,v1=.01)
            diff = {k:abs(b[k]-c[k]) for k in limits if k in b}
            fail = [k for k,d in diff.items() if d>=limits[k]]
            if case=="fall" and any(abs(y["error_m"]/x["error_m"]-.5)>1e-6 for x,y in [(a,b),(b,c)]):
                fail.append("order")
            results[solver+"_"+case] = dict(ms_2_1_05=data,delta=diff,failed=fail)
            print(solver,case,[r["failed"] for r in data],fail,flush=True)
    (out/"summary.json").write_text(json.dumps(results,indent=2))
    if any(x["failed"] or any(r["failed"] for r in x["ms_2_1_05"]) for x in results.values()):
        raise AssertionError("physics criteria failed")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
