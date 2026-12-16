"""External training reader smoke test. Requires optional ultralytics and torch."""
from pathlib import Path
import sys
import json

import torch
import ultralytics
from ultralytics.data.utils import check_det_dataset
from ultralytics.data.dataset import YOLODataset

root=Path(sys.argv[1]).resolve()
print(ultralytics.__version__,torch.__version__)
data=check_det_dataset(str(root/"dataset.yaml"),autodownload=False)
expected=json.loads((root/"manifest.json").read_bytes())
for part in ("train","val","test"):
    ds=YOLODataset(img_path=data[part],data=data,augment=False,imgsz=640,cache=False,task="detect")
    assert {Path(x).stem for x in ds.im_files}=={k for k,v in expected["frames"].items() if v["split"]==part}
    assert len(ds)==len(set(ds.im_files))
    count=sum(len(x["cls"]) for x in ds.labels)
    assert count==sum(len(p.read_bytes().splitlines()) for p in (root/"labels"/part).glob("*.txt"))
    batch=next(iter(torch.utils.data.DataLoader(ds,batch_size=3,collate_fn=ds.collate_fn)))
    print(part,len(ds),count,batch["img"].shape,flush=True)
