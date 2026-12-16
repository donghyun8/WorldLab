"""Run from project root with python -m examples.inventory SOURCE DB EXPORT."""
import argparse
from dataset import Inventory


def main(source, db, destination):
    inv = Inventory(db)
    for c in inv.rebuild(source):
        print(c["name"], c["state"], c["frames"], c["plan"]["seed"])
    print(inv.errors()[:5])
    print(inv.statistics())
    for r in inv.search(mode="scene",distance=(.7,1.1),pixels=(100,None),limit=3):
        sample = inv.load(r["fid"])
        print(sample["objects"][r["target"]],sample["K"],sample["T_optical_from_world"])
        if "instance_id" in sample and "depth_m" in sample:
            mask = sample["instance_id"] == sample["objects"][r["target"]]["instance_id"]
            print(sample["rgb"].shape if "rgb" in sample else None,sample["depth_m"][mask].mean())
    # Use at least three distinct batches and object layouts for a three-way split.
    recipe = inv.split(seed=725,by="layout")
    print(recipe["counts"],len(inv.dataset(split="val")))
    print(inv.export(destination,classes=["test_object","mug"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("source","db","destination"):
        p.add_argument(key)
    main(**vars(p.parse_args()))
