"""Portable training images and labels, keeping shared base and validation data once."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

from experiments.collect_e import CLASSES
from experiments.train_e import sha


def package(root,dest):
    with ZipFile(dest,"x",compression=ZIP_DEFLATED,compresslevel=3) as z:
        for key in ("base","background","randomExtra","focusExtra"):
            data=root/key
            manifest=json.loads((data/"manifest.json").read_bytes())
            z.write(data/"manifest.json",key+"/manifest.json")
            for fid,item in manifest["frames"].items():
                for folder,ext,k in [("images","png","image"),("labels","txt","label")]:
                    name="/".join((key,folder,item["split"],fid+"."+ext))
                    assert sha(root/name)==item[k]
                    z.write(root/name,name,compress_type=ZIP_STORED)
        for letter,version in zip("ABC",["initial","random","focus"]):
            config=json.loads((root/version/"dataset.yaml").read_bytes())
            assert config["names"]==CLASSES
            for k in ["train","val","test"]:
                config[k]=[Path(p).relative_to(root).as_posix() for p in config[k]]
            z.writestr(letter+".yaml",json.dumps(config,indent=2))
            z.write(root/version/"manifest.json",letter+"-manifest.json")
    with ZipFile(dest) as z:
        assert z.testzip() is None
        print(len(z.namelist()),dest.stat().st_size)


if __name__=="__main__":
    package(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
