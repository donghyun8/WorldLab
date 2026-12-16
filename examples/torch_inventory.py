"""Optional ML environment. No model or training required."""
import argparse
import torch
from torch.utils.data import DataLoader

from dataset import Inventory


def batch(samples):
    images = torch.stack([torch.from_numpy(s["rgb"]).permute(2,0,1) for s in samples])
    annotations = [[(v["semantic"],v["xyxy"]) for v in s["objects"].values()
                    if v["visible_pixels"]] for s in samples]
    return images,annotations


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("db")
    p.add_argument("--workers",type=int,default=0)
    args=p.parse_args()
    items=Inventory(args.db).dataset(split="train")
    loader=DataLoader(items,batch_size=4,collate_fn=batch,num_workers=args.workers)
    images,targets=next(iter(loader))
    print(torch.__version__,len(items),images.shape,images.dtype,[len(t) for t in targets])
