"""Real MuJoCo/Godot gate, including real TCP failures and file corruption."""
from dataclasses import asdict
import json

import numpy as np
import psutil
import pytest

from core import scene
from core.ipc import connect, ProtocolError
from physics.control import Vision, state_control
from physics.world import World
from sensors.camera import capture
from sensors.episode import audit
from spike_e import MANIFEST, STRIDE, METHOD, run, sensor
from verify_e import check


def config():
    return scene.load(MANIFEST)


def test_actuation():
    w = World(config(),"fixed")
    assert w.model.nu == 2
    assert np.array_equal(w.model.actuator_ctrlrange,[[-1.55,1.55],[-2.1,2.1]])
    for j in w.robot["links"]:
        joint = w.model.joint(j["joint"])
        assert joint.axis.tolist()==[0,0,1] and joint.limited and list(joint.range)==j["limits"]
    for part in w.robot["parts"]:
        geom = w.model.geom(part["id"])
        assert geom.contype and geom.conaffinity
    s = w.observe()
    for invalid in ([0],[0,float("inf")],[0,0,0]):
        with pytest.raises(ValueError):
            w.drive(invalid)
    assert w.drive([5,-4])==[1.55,-2.1]
    t = w.observe(STRIDE)
    assert t.arm.ctrl==(1.55,-2.1) and t.arm.torque==(14,-5)
    assert s.arm.q!=t.arm.q!=t.arm.ctrl and t.arm.dq!=s.arm.dq
    assert not np.array_equal(state_control(1,s.arm.q,s.arm.dq),state_control(1,t.arm.q,t.arm.dq))
    assert w.reset().arm==s.arm


@pytest.mark.engine
@pytest.mark.parametrize("camera",["fixed","far","mounted"])
def test_link_projection_reset(camera):
    cfg = config()
    w = World(cfg,camera)
    maxima = []
    with connect(cfg,15,renderer=METHOD,worker=True) as link:
        for j in range(4):
            req = sensor(cfg,camera,"full",str(j))
            if j:
                link.reset(w.reset())
            for i in range(16):
                if i and j<2:
                    # Static single-axis fixtures. No kinematic assignment in control runs.
                    w.observe(1)
                    w.data.joint(w.robot["links"][j]["joint"]).qpos[0] = (
                        np.linspace(-.92,.15,15) if j==0 else np.linspace(.42,1.65,15))[i-1]
                    other = w.robot["links"][1-j]
                    w.data.joint(other["joint"]).qpos[0] = other["initial"]
                    w.data.qvel[:] = 0
                elif i:
                    w.drive([.13,.55] if i%10<5 else [-.83,1.25])
                    w.observe(STRIDE)
                s = w.observe()
                images,meta = capture(link,s,req)
                score = check(w.robot,asdict(s.arm),meta,images)
                maxima.append(score["raster"])
                if i==0:
                    if j==0:
                        initial, baseline = s, images
                    assert s.arm==initial.arm and s.preview==initial.preview and s.simulation_tick==0
                    assert all(np.array_equal(baseline[k],a) for k,a in images.items())
                    assert meta["tag"]["scene_revision"]==str(initial.scene_revision+j)
                elif j==2 and i==3:
                    with pytest.raises(ValueError,match="projection"):
                        check(w.robot,asdict(s.arm),meta,previous)
                previous = images
    print("RESET",camera, "frames",len(maxima),"worst",max(maxima))


@pytest.mark.engine
def test_vision_episode(tmp_path):
    dest = run(tmp_path,steps=500,save=True,measure=False)
    ep = dest/"episode"
    results = audit(ep,config())
    assert results["replayed"]==500 and results["raster"]<.5
    from PIL import Image
    image = np.array(Image.open(ep/"00000"/"rgb.png"))
    home = [-.45,1.]
    cmd,_ = Vision(home)(0,image)
    shifted,_ = Vision(home)(0,np.roll(image,6,axis=1))
    assert abs(cmd[0]-shifted[0])>.01
    with pytest.raises(ValueError,match="marker lost"):
        Vision(home)(0,np.zeros_like(image))
    info = ep/"episode.json"
    orig = json.loads(info.read_bytes())
    t = orig["observations"][4]["transition"]
    for key in ("applied_rad","action_apply_tick"):
        old = t[key]
        t[key] = [0.,0.] if isinstance(old,list) else 0
        info.write_text(json.dumps(orig))
        with pytest.raises(ValueError,match="action"):
            audit(ep,config())
        t[key] = old
    info.write_text(json.dumps(orig))
    (ep/"00002"/"rgb.png").write_bytes(b"broken")
    with pytest.raises(ValueError,match="corrupted"):
        audit(ep,config())


@pytest.mark.engine
def test_mounted_state_loop(tmp_path):
    path = run(tmp_path,mode="rgbd",steps=500,policy="state",camera="mounted",save=True,measure=False)
    result = json.loads((path/"result.json").read_bytes())["summary"]
    assert result["audit"]["replayed"]==500 and result["speed"]["maximum"]>4
    assert result["reads"]==1000 and result["drops"]==0


@pytest.mark.engine
@pytest.mark.parametrize("kind",["delay","disconnect","kill","wrong_id","replay","truncate","interrupt"])
def test_fail_closed(kind,tmp_path,monkeypatch):
    from core.ipc import GODOT
    if GODOT.is_file():  # log the actual engine exit status without the console launcher
        monkeypatch.setenv("GODOT_EXE",str(GODOT))
    def fault(i,link,req,w):
        if kind=="replay":
            if i==-1:
                req["robot"]["fault"]="cache"
            if i==0:
                req["robot"]["fault"]="replay"
            return
        if i!=2:
            return
        if kind=="interrupt":
            raise InterruptedError("recording interrupted")
        if kind=="kill":
            process = psutil.Process(link.engine_pid)
            assert process.name().lower().startswith("godot") and process in psutil.Process().children(recursive=True)
            process.terminate()
            process.wait(5)
        elif kind in ("delay","truncate"):
            link.timeout=.25
            if kind=="delay":
                req["delay_ms"]=800
            else:
                req["robot"]["fault"]=kind
        else:
            req["robot"]["fault"]=kind
    expected = dict(delay=TimeoutError,truncate=TimeoutError,disconnect=ConnectionError,
                    kill=OSError,wrong_id=ProtocolError,replay=ProtocolError,interrupt=InterruptedError)
    with pytest.raises(expected[kind]):
        run(tmp_path,steps=4,save=True,measure=False,inject=fault)
    failed, = tmp_path.iterdir()
    aborted = failed/"episode.aborted"
    assert aborted.is_dir() and not (failed/"episode").exists()
    assert len(list(aborted.iterdir()))==(0 if kind=="replay" else 2)
    with pytest.raises(ValueError,match="unpublished"):
        audit(aborted,config())
    if kind!="interrupt":
        diag = json.loads((failed/"faults.jsonl").read_bytes())
        print("FAULT",kind,json.dumps(diag),flush=True)
        assert diag["incomplete"] and "exit_code" in diag
        assert int(diag["last_good"]["request_id"])+1==int(diag["attempted"]["request_id"])
        assert diag["timeout"]==(kind in ("delay","truncate"))
        if kind=="truncate":
            assert diag["missing_bytes"]==100
        if kind=="replay":
            assert diag["received"]==diag["last_good"]
            assert diag["received"]["episode_id"]!=diag["attempted"]["episode_id"]
        if kind=="wrong_id":
            assert diag["received"]["request_id"]=="-1"
    else:
        print("FAULT interrupt 2 staged observations, none published")
    recovered = run(tmp_path,steps=3,save=True,measure=False)
    doc = json.loads((recovered/"episode"/"episode.json").read_bytes())
    if kind!="interrupt":
        assert doc["episode_id"]!=diag["attempted"]["episode_id"]
    first = doc["observations"][0]
    assert first["observation_tick"]==0 and first["state"]["dq"]==[0,0]
    assert first["state"]["ctrl"]==first["state"]["q"]==[-.45,1.]
    assert audit(recovered/"episode",config())["replayed"]==3

def test_abandoned_episode(tmp_path):
    from sensors.episode import recover
    run_dir = tmp_path/"closed"
    (run_dir/"episode.writing").mkdir(parents=True)
    recover(tmp_path)
    assert (run_dir/"episode.aborted").is_dir()
    with pytest.raises(ValueError,match="unpublished"):
        audit(run_dir/"episode.aborted",config())

