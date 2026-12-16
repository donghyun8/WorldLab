"""Three independent layouts, including a controlled full occlusion."""
import sys
from pathlib import Path

from sdk.capture import Collection, Plan, baseline


def collect(out):
    for i, mode in enumerate(("scene", "orbit", "condition")):
        layout = baseline()
        objects = layout["objects"]
        objects["sample_13"]["position_m"][1] += .08 * i
        extra = {}
        if mode == "condition":
            layout["camera"] = dict(position_m=[-1.9,-1.,1.0325], quat_xyzw=[-.5,.5,.5,-.5])
            objects["sample_13"]["position_m"] = [-1.135,-1.,1.0325]
            objects["brick_15"].update(position_m=[-.86,-1.,1.0325],quat_xyzw=[0,0,0,1])
            extra = dict(variable="occlusion",other="sample_13",shift=(-.2,.2))
        plan = Plan(name=("Workbench","Turntable","Occlusion")[i], mode=mode, count=9,
                    target=("sample_13","drum_14","brick_15")[i], seed=812+i,
                    group="mat-"+str(i), include_negatives=True, **extra)
        job = Collection(plan, out, layout)
        result = job.run()
        print(job.root, result["state"], result["committed"], result["reasons"],flush=True)
        assert result["committed"] == plan.count


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
