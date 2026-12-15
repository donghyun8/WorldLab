"""Read-only, post-run continuity audit of a full bench_d.py recording."""
import argparse
import hashlib
import json
from pathlib import Path

from sensors.camera import digest


def audit(directory):
    result=json.loads((directory/"results.json").read_text())
    summary=result["summary"]
    n=summary["requested"]
    if n!=summary["committed"]:
        raise ValueError("requires a run that stored every frame")
    stamps=hashlib.sha256()
    frames=directory/"frames"
    entries=sorted(frames.iterdir())
    assert len(entries)==n
    previous=None
    episodes=set()
    reset_indices=[]
    # Workshop has deterministic motion and an identical initial scene at Reset.
    repeated={}
    matches=0
    for i,path in enumerate(entries):
        assert path.name==f"{i:05d}"
        meta=json.loads((path/"frame.json").read_bytes())
        tag=meta["tag"]
        assert meta["status"]=="committed"
        assert tag["render_profile_id"]==summary["profile"]==digest(meta["profile"])
        assert meta["sensor"]["main_disabled"] and meta["sensor"]["worker"]
        assert meta["sensor"]["vsync"]==0
        assert int(tag["request_id"])==summary["warmup"]+2+i
        assert int(tag["scene_revision"])==1+i//1000
        tick=i%1000 if i>=1000 else summary["warmup"]+1+i
        assert int(tag["simulation_tick"])==tick
        if previous:
            assert all(previous[k]==tag[k] for k in ("camera_id","calibration_id","modalities"))
            if previous["episode_id"]!=tag["episode_id"]:
                assert tick==0 and tag["episode_id"] not in episodes
                reset_indices.append(i)
            else:
                assert tick==int(previous["simulation_tick"])+1
        episodes.add(tag["episode_id"])
        previous=tag
        passes=meta["sensor"]["passes"]
        assert set(passes)==set(tag["modalities"])
        pixels=hashlib.sha256()
        for key,part in sorted(passes.items()):
            assert part["tag"]==tag
            with (path/(key+".png")).open("rb") as f:
                data=f.read()
                header=data[:26]
                pixels.update(data)
            assert header[:8]==bytes.fromhex("89504e470d0a1a0a")
            assert int.from_bytes(header[16:20],"big")==part["size"][0]
            assert int.from_bytes(header[20:24],"big")==part["size"][1]
            assert list(header[24:26])==([8,2] if key=="rgb" else [16,0])
        digest_at_tick=pixels.digest()
        if tick in repeated:
            assert repeated[tick]==digest_at_tick, (path, tick, "PNG changed across Reset")
            matches+=1
        else:
            repeated[tick]=digest_at_tick
        stamps.update(json.dumps(tag,sort_keys=True).encode())
    assert stamps.hexdigest()==summary["stamp_sha256"]
    assert len(reset_indices)==summary["resets"]
    print("D_AUDIT",json.dumps(dict(label=summary["label"],committed=n,
            same_tick_png_matches=matches,episodes=len(episodes),reset_before_indices=reset_indices,stamp_sha256=stamps.hexdigest())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",type=Path,nargs="+")
    for directory in p.parse_args().runs:
        audit(directory)
