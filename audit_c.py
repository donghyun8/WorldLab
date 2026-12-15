"""Post-run audit for the recorded capture phase of a Studio benchmark."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sensors.camera import digest, MODES

def audit(folder):
    data=json.loads((folder/"bench.json").read_bytes())
    rows=data["rows"]
    frames=sorted((folder/"frames").iterdir())
    samples=[r for r in rows if r["stage"]=="capture"]
    assert len(samples)==len(frames)==data["committed"]
    assert data["reads"]==3*len(samples)
    assert data["resolution"]==[1920,1080]
    for stage,stats in data["stats"].items():
        selected=[r for r in rows if r["stage"]==stage]
        for key,metric in stats.items():
            if key=="fps":
                assert np.isclose(metric,1000/stats["wall_ms"]["mean"])
                continue
            col=np.array([r[key] for r in selected])
            np.testing.assert_allclose([metric["mean"],metric["p95"],metric["p99"]],
                                       [col.mean(),*np.percentile(col,[95,99])])
    stamps=hashlib.sha256()
    previous=None
    for path,row in zip(frames,samples):
        m=json.loads((path/"frame.json").read_bytes())
        tag=m["tag"]
        assert m["status"]=="committed" and set(tag["modalities"])==set(MODES)
        assert tag==m["presented"]["tag"] and m["presented"]["mounted"]
        assert tag["episode_id"]==data["version"] and tag["scene_revision"]=="1"
        assert tag["render_profile_id"]==digest(m["profile"])==digest(data["profile"])
        assert int(path.name)==row["shot_request"]==int(tag["request_id"])
        assert int(tag["simulation_tick"])==row["shot_tick"]
        if previous:
            assert int(tag["request_id"])==int(previous["request_id"])+1
            assert tag["camera_id"]==previous["camera_id"] and tag["calibration_id"]==previous["calibration_id"]
            assert int(tag["simulation_tick"])==int(previous["simulation_tick"])+8
        previous=tag
        stamps.update(json.dumps(tag,sort_keys=True).encode())
        arrays={}
        for k in MODES:
            part=m["sensor"]["passes"][k]
            assert part["tag"]==tag and part["size"]==[640,480]
            with Image.open(path/(k+".png")) as img:
                arrays[k]=np.array(img)
            assert arrays[k].dtype==(np.uint8 if k=="rgb" else np.uint16)
            assert arrays[k].shape==((480,640,3) if k=="rgb" else (480,640))
        ids=arrays["instance_id"]
        assert np.array_equal(ids==0,arrays["depth"]==0)
        assert np.isin(ids,[0,*m["instances"].values()]).all()
    print("C_AUDIT",folder.name,len(frames),"frames",stamps.hexdigest(),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folders",type=Path,nargs="+")
    for d in p.parse_args().folders:
        audit(d)
