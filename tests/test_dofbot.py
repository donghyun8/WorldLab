"""USD reference transforms, motor/mimic response, and live Godot captures."""
from core import transforms as tf
import os
from pathlib import Path
import numpy as np
import pytest
from dofbot import Arm, connect, config, demo, frame, settings, telemetry, viewpoint
from sensors.camera import capture
from sensors.storage import commit


# Robot data is an optional local import. A partial conversion must still fail.
pytestmark = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "godot/models/dofbot").exists(),
    reason="DOFBOT Pro model absent. See README for the optional USD import.",
)


def test_imported_arm():
    a=Arm()
    assert (a.model.nbody,a.model.njnt,a.model.nu,a.model.neq)==(15,11,6,5)
    assert np.max(a.init_errors)<1e-6
    assert np.allclose(np.degrees(a.data.qpos[:6]),[0,-15,-37,-88,0,0])
    errors=[]
    limits=a.model.jnt_range
    ranges=[]
    for i in range(200):
        a.step(demo(a.home,i/25),20 if i else 0)
        q=a.data.qpos
        assert np.isfinite(q).all() and (q>=limits[:,0]).all() and (q<=limits[:,1]).all()
        assert abs(a.data.time-i/25)<1e-9
        errors.append(max(abs(q-a.S@q[a.idx])))
        ranges.append(q[a.idx].copy())
    assert np.min(np.ptp(ranges,axis=0))>.1
    assert max(errors)<1e-3
    print("USD reference errors (m, rotation component)",np.max(a.init_errors,axis=0))
    print("max mimic rad",max(errors),"excursion degrees",np.degrees(np.ptp(ranges,axis=0)))


@pytest.mark.engine
def test_dofbot_views():
    a=Arm()
    req=config(a.cfg,"forward_plus","dofbot-test")
    snapshots=[]
    for i in range(101):
        a.step(demo(a.home,i/25),20 if i else 0)
        if i in (0,1,50,51,52,53,99,100):
            snapshots.append(a.observe(viewpoint(a),i>=52))
    expected=[]
    seen=set()
    with connect(a.cfg,timeout=20,renderer="forward_plus",worker=True) as link:
        for snap in snapshots[::2]:
            arrays,meta=capture(link,snap,req)
            labels=arrays["instance_id"]
            ids=set(np.unique(labels).tolist()) & {l["instance_id"] for l in a.links}
            if snap.preview!=snap.wrist:
                assert len(ids)==14
            elif snap.simulation_tick==1040:
                assert ids=={1109,1111}  # two jaw tips near the bottom of the wrist view
            else:
                # When fully open the jaws leave the image. Check actual mat ID
                # and independent camera-ray intersection with the top surface.
                mat=next(x for x in a.cfg["objects"] if x["id"]=="target_12")
                assert not ids and labels[240,320]==mat["instance_id"]
                ray=tf.rotation(snap.preview.quat_xyzw)@np.array([.5/480,-.5/480,-1])
                z=(mat["position_m"][2]+mat["size_m"][2]/2-snap.preview.position_m[2])/ray[2]
                assert abs(z-float(arrays["depth"][240,320]))<.00005
            seen.update(ids)
            print("sensor",snap.simulation_tick,"robot IDs",sorted(ids))
            expected.append(arrays)
    assert len(seen)==14
    with connect(a.cfg,timeout=20,renderer="forward_plus",gameplay=True) as link:
        for i,snap in enumerate(snapshots):
            play=settings(auto=True,mounted=True,trigger=bool(i%2))
            play["dofbot"]=telemetry(a,snap,True,0,i>=4)
            info,shot,_=frame(link,snap,req,play)
            if i%2==0:
                assert shot is None
                continue
            arrays,meta=shot
            prev=snapshots[i-1]
            assert int(meta["tag"]["simulation_tick"])==prev.simulation_tick
            for key,image in arrays.items():
                np.testing.assert_array_equal(image,expected[i//2][key])
            print("shutter",prev.simulation_tick,"worker gameplay exact",list(arrays))
            if os.getenv("DOFBOT_EVIDENCE"):
                root=Path(os.environ["DOFBOT_EVIDENCE"])
                root.mkdir(exist_ok=True,parents=True)
                meta["joint_rad"]=list(prev.angles)
                meta["joint_names"]=[a.model.joint(j).name for j in range(a.model.njnt)]
                meta["mount"]="wrist" if i>=4 else "free"
                commit(root,str(prev.simulation_tick),arrays,meta,2**28)
                np.save(root/str(prev.simulation_tick)/"depth_m.npy", arrays["depth"])
