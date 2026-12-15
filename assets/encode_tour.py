"""Encode the 409 actual window captures in order. No interpolation or overlays."""
import argparse
from pathlib import Path
import subprocess

from PIL import Image

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path,help="tour run directory containing video/")
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    paths=sorted((args.run/"video").glob("*"))
    if [p.stem for p in paths] != [f"{i:04d}" for i in range(409)]:
        raise ValueError("missing or duplicated game frame")
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-n","-f","rawvideo","-pix_fmt","rgb24",
         "-s","1920x1080","-r","24","-i","pipe:0","-an","-c:v","libx264","-threads","4",
         "-preset","veryfast","-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(args.out)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        for f in paths:
            with Image.open(f) as im:
                if im.size!=(1920,1080):
                    raise ValueError(f)
                ff.stdin.write(im.convert("RGB").tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("encoding failed")
    print("Encoded",len(paths),"frames to",args.out)
