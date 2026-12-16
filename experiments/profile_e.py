"""Instrument the deployed YOLO adapter. No image dumps during timed sections."""
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter_ns as ns

from experiments.detectors import Yolo
from experiments.collect_e import studio, Inventory, connect, publish
from sdk.deploy import Runner, Config
from sdk.capture import stats
from sdk.evaluation import offline_item

PLUGIN="experiments.profile_e:Timed"


class Timed(Yolo):
    def host_tensor(self,inputs):
        start=ns()
        tensor=super().host_tensor(inputs)
        self.cpu_ms=(ns()-start)/1e6
        return tensor

    def transfer(self,tensor):
        start=ns()
        x=super().transfer(tensor)
        self.copy_ms=(ns()-start)/1e6
        return x

    def predict(self,inputs,threshold):
        start=ns()
        out=super().predict(inputs,threshold)
        out.update(start_ns=start,finish_ns=ns())
        out["ms"].update(host=self.cpu_ms,transfer=self.copy_ms)
        return out


def analyze(rows):
    return {k:stats([r[k] for r in rows]) for k in rows[0]}


def isolate(root,device):
    obs=offline_item(Inventory(root/"base.db"),Inventory(root/"base.db").search(limit=1,split="val")[0]["fid"])[0]
    with Runner(Config(PLUGIN,str(root/"A.pt"),device,320,.25,.5,20)) as r:
        def one():
            return r.sync(replace(obs,observed_ns=ns()),{})["ms"]
        for _ in range(8):
            one()
        start=ns()
        records=[one() for _ in range(100)]
        return dict(rate=1e11/(ns()-start),latency=analyze(records),rows=records)


def game(root,device,mode):
    s=studio(root/"profile")
    with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=25) as link:
        def step(*args):
            info,shot,m=s.update(link,.016,script=list(args))
            if s.panel and s.panel.error:
                raise RuntimeError(s.panel.error)
            return info,shot,m
        step()
        step(["key",80])
        step()
        fields=[["field","adapter"],["field","adapter"],["field","module",PLUGIN],
                ["field","path",str(root/"A.pt")],["field","timeout","20"]]
        if device=="cuda":
            fields.append(["field","device"])
        if mode=="sync":
            fields.append(["field","mode"])
        step(*fields,["action","start"])
        step()
        r=s.panel.runner
        try:
            while r.done<8:
                step()
            assert r.model["device"]==device and s.panel.mode==mode
            done,dropped=r.done,r.dropped
            sensor=[]
            rows=[]
            shown=s.cmd["shown"]
            ages=[]
            t=ns()
            for i in range(180):
                prev=r.done
                info,shot,m=step()
                assert shot
                sensor.append(m)
                if r.done>prev:
                    x=s.panel.record
                    ms=x["ms"]
                    rows.append(dict(ms,wait_sensor_queue_ipc=(x["start_ns"]-x["observed_ns"])/1e6,
                                     return_poll=ms["e2e"]-(x["finish_ns"]-x["observed_ns"])/1e6))
                ages.append(m["prediction_age_ms"])
            seconds=(ns()-t)/1e9
            end=info["shown"]
            elapsed=(end["time"]-shown["time"])/1e6
            assert r.done-done==len(rows)
            return dict(rate=len(rows)/seconds,sensor_rate=(end["generation"]-shown["generation"])/elapsed,
                        draw=(end["draw"]-shown["draw"])/elapsed,dropped=r.dropped-dropped,
                        queue_peak=r.peak,latency=analyze(rows),sensor=analyze(sensor),age=stats(ages),
                        rows=rows,updates=sensor)
        finally:
            s.panel.close()


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    for device in ("cpu","cuda"):
        for mode in ("isolated","live","sync"):
            label=f"{mode}-{device}"
            data=isolate(root,device) if mode=="isolated" else game(root,device,mode)
            print(label,data["rate"],flush=True)
            publish(root/(label+".json"),data)
