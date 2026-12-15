"""WorldLab Spike E | measured synchronous 2R control."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter_ns as ns
from uuid import uuid4

import mujoco as mj
import numpy as np
import psutil

from bench_d import Dedicated, CONFIGS, CLIP
from core import scene, transforms as tf
from core.ipc import connect
from physics.control import Vision, state_control
from physics.world import World, Pose
from sensors.camera import capture, request
from sensors.episode import Episode, json_state, recover
from verify_e import require, check

MANIFEST = Path(__file__).parent/"scenes/robot.json"
STRIDE = 10
METHOD = "forward_plus"


def sensor(cfg, camera, mode, episode):
    size, modes = CONFIGS[mode]
    req = request(cfg,METHOD,episode,size,CLIP,modes=modes,binary=True,lit=True,camera_id=camera)
    eye = [-3.75,-.36,1.78]
    overview = Pose(eye,tf.matrix_quat_xyzw(tf.preview_rotation(eye,[-2.51,.47,.82])))
    req["robot"] = dict(overview=overview.godot(engine_camera=True))
    return req


def stats(values):
    a = np.asarray(values)
    return dict(mean=a.mean(),p95=np.percentile(a,95),p99=np.percentile(a,99),maximum=float(a.max()))


def run(out, mode="rgb", steps=500, policy="vision", camera="fixed", save=False, game=False,
        video=False, measure=True, inject=None):
    cfg = scene.load(MANIFEST)
    eid = uuid4().hex
    path = out/f"{mode}-{policy}-{camera}-{'game' if game else 'worker'}-{'save' if save else 'live'}-{eid[:6]}"
    recover(out)
    path.mkdir(parents=True)
    (path/"owner.pid").write_text(str(psutil.Process().pid))
    print("BEGIN",path,flush=True)
    world = World(cfg,camera)
    if steps<=0 or (mode=="state" and (save or game or policy!="state")) or (video and not game):
        raise ValueError("invalid run")
    if policy=="vision" and camera!="fixed":
        raise ValueError("image controller calibrated for fixed camera only")
    if video:
        (path/"video").mkdir()
    controller = Vision([x["initial"] for x in world.robot["links"]])
    samples, periods, observations, actions = [], [], [], []
    python = psutil.Process()
    link = log = meter = None
    with ExitStack() as stack:
        if mode!="state":
            link = stack.enter_context(connect(cfg,timeout=15,renderer=METHOD,worker=not game,
                                               gameplay=game,diagnostics=path/"faults.jsonl"))
            req = sensor(cfg,camera,mode,eid)
            req["robot"]["info"] = "WORLDLAB   /   2R"
            # Prime GPU and counters under another episode, then reset all physics.
            warm = sensor(cfg,camera,mode,eid+"-warm")
            warm["robot"]["info"] = "WORLDLAB   /   2R"
            for j in range(5):
                if inject and j==4:
                    inject(-1,link,warm,world)
                _,meta = capture(link,world.observe(STRIDE if j else 0),warm)
            process = psutil.Process(meta["sensor"]["pid"])
            if measure:
                meter = Dedicated(process.pid)
                stack.callback(meter.close)
            s = world.reset()
            link.reset(s)
            if save:
                log = stack.enter_context(Episode(path/"episode",cfg,req,steps,STRIDE,policy,s.scene_revision))
        else:
            s = world.observe()
        for i in range(steps+1):
            require(s.simulation_tick==i*STRIDE and abs(s.time_ns-world.data.time*1e9)<1,"physics tick")
            if link:
                if game:
                    q1,q2 = np.degrees(s.arm.q)
                    req["robot"]["info"] = (f"{camera.upper()}    /    {policy.upper()}    ·    {s.time_ns/1e9:05.2f} s"
                                          f"\nJ1   {q1:+06.1f}°     J2   {q2:+06.1f}°")
                if video:
                    req["robot"]["record"] = (path/"video"/f"{i:04d}.jpg").resolve().as_posix()
                if inject:
                    inject(i,link,req,world)
                arrays,meta = capture(link,s,req)
                available = ns()
                data = meta["sensor"]
                require(data["worker"]!=game and data["main_disabled"]!=game and
                        (not game or (data["size"]==[1920,1080] and data["calls"]>0)), "viewport")
                require(meta["tag"]["simulation_tick"]==str(i*STRIDE) and
                        meta["tag"]["episode_id"]==eid and meta["tag"]["scene_revision"]==str(s.scene_revision)
                        and data["generation"]==link.serial==i+6
                        and data["reads"]==link.serial*len(arrays),"frame drop or tick mismatch")
                state = json_state(s)
                accuracy = check(cfg["robot"],state,meta,arrays)
                observation = dict(**accuracy,draw=meta["draw"],stamp_us=data["stamp_us"],reads=data["reads"],
                                   generation=data["generation"],read_ms=data["read_us"]/1000,**link.times)
                observations.append(observation)
            else:
                available = ns()
            if i:
                periods.append((available-last)/1e6)
            else:
                first = available
            last = available
            if i%50==0 or i==steps:
                sample = dict(step=i,python=python.memory_info().rss)
                if link:
                    sample.update(godot=process.memory_info().rss,engine=data["vram_bytes"])
                    if meter:
                        sample["dedicated"] = meter.read()
                samples.append(sample)
            t = ns()
            if log:
                row = dict(state=state,simulation_tick=s.simulation_tick,observation_tick=i*STRIDE,
                           observation_available_ns=available,time_ns=s.time_ns)
                log.append(row,arrays,meta)
            storage_ms = (ns()-t)/1e6 if log else 0.
            if i==steps:
                break
            start = ns()
            if policy=="vision":
                cmd, distance = controller(i,arrays["rgb"])
            else:
                cmd,distance = state_control(i,s.arm.q,s.arm.dq),None
            inference_end = ns()
            applied = world.drive(cmd)
            applied_ns = ns()
            tick = s.simulation_tick
            if log:
                row["transition"] = dict(command_rad=cmd.tolist(),applied_rad=applied,action_apply_tick=tick,
                                         end_exclusive=tick+STRIDE,next=i+1,inference_start_ns=start,
                                         inference_end_ns=inference_end, applied_ns=applied_ns,
                                         done=i==steps-1,reason="horizon" if i==steps-1 else None)
            before = ns()
            s = world.observe(STRIDE)
            physics_ms = (ns()-before)/1e6
            require(list(s.arm.ctrl)==applied,"actuator command")
            actions.append(dict(physics_ms=physics_ms,obs_action_ms=(applied_ns-available)/1e6,
                                compute_ms=(inference_end-start)/1e6,storage_ms=storage_ms,
                                speed=max(map(abs,s.arm.dq)),tracking_px=distance))
            if (i+1)%250==0:
                print("step",i+1,flush=True)
        elapsed = (last-first)/1e9
    result = dict(run=path.name,episode=eid,steps=steps,seconds=elapsed,policy_hz=steps/elapsed,
                  physics_hz=steps*STRIDE/elapsed,period_ms=stats(periods),
                  peak_mib={k:max(x[k] for x in samples)/2**20 for k in samples[0] if k!="step"},
                  **{k:stats([a[k] for a in actions]) for k in actions[0] if k!="tracking_px"})
    if link:
        x,y = observations[0], observations[-1]
        seconds = (y["stamp_us"]-x["stamp_us"])/1e6
        result.update(sensor_hz=(y["generation"]-x["generation"])/seconds,
                      rendered_hz=(y["draw"]-x["draw"])/seconds if game else None,
                      engine_hz=(y["draw"]-x["draw"])/seconds,
                      reads=y["reads"]-x["reads"],drops=steps-(y["generation"]-x["generation"]),
                      **{k:stats([v[k] for v in observations[1:]]) for k in
                         ("continuous","raster","node","extrinsic","fk","exchange_ms","decode_ms","read_ms")})
        if policy=="vision" and steps>=50:
            e = np.array([a["tracking_px"] for a in actions])[:steps//50*50].reshape(-1,50)
            result.update(start_px=e[:,0].mean(),end_px=e[:,-1].mean(),worst_end_px=e[:,-1].max())
            require((e[:,-1]<e[:,0]).all(),"no tracking improvement")
        if log:
            result["audit"] = log.audit
    detail = dict(summary=result,periods=periods,samples=samples,actions=actions,observations=observations)
    (path/"result.json").write_text(json.dumps(detail,allow_nan=False),encoding="utf8")
    print("RESULT",json.dumps(result),flush=True)
    return path

def physics(out):
    w = World(scene.load(MANIFEST))
    w.observe(100)
    rates = []
    for _ in range(5):
        t = ns()
        mj.mj_step(w.model,w.data,nstep=100000)
        rates.append(100000*1e9/(ns()-t))
    result = dict(steps_s=rates,mean=np.mean(rates),rss_mib=psutil.Process().memory_info().rss/2**20)
    print("PHYSICS",json.dumps(result))
    (out/"physics.json").write_text(json.dumps(result))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("captures/e"))
    p.add_argument("--mode",choices=["state",*CONFIGS,"suite"],default="rgb")
    p.add_argument("--camera",choices=["fixed","far","mounted"],default="fixed")
    p.add_argument("--policy",choices=["vision","state"],default="vision")
    p.add_argument("--steps",type=int,default=500)
    for opt in ("save","game","video"):
        p.add_argument("--"+opt,action="store_true")
    args = vars(p.parse_args())
    out = args["out"]
    out.mkdir(exist_ok=True,parents=True)
    if args["mode"]=="suite":
        physics(out)
        run(out,"state",max(args["steps"],5000),"state")
        for mode in ("rgb","rgbd","full"):
            for save in (False,True):
                run(out,mode,args["steps"],save=save)
        run(out,"rgb",args["steps"],game=True)
        for camera in ("mounted","far"):
            run(out,"full",args["steps"],policy="state",camera=camera,save=True)
    else:
        run(**args)

