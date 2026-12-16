"""Optional detectors. Only the model process imports OpenCV or torch."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from sdk.detection import Adapter, Transform


class Square(Adapter):
    def prepare(self, rgb):
        h,w=rgb.shape[:2]
        self.transform=t=Transform.fit(w,h,self.size)
        l,a,r,b=t.padding
        return cv2.copyMakeBorder(cv2.resize(rgb,t.resized),a,b,l,r,cv2.BORDER_CONSTANT,value=(114,114,114))

    def mapped(self,rows):
        for x,y,r,b,score,index in rows:
            yield int(index),float(score),self.transform.restore([x,y,r,b])


class Color(Square):
    """OpenCV connected components on RGB-derived HSV. Confidence is mask occupancy."""
    def __init__(self,path,device,size):
        if device!="cpu":
            raise ValueError("OpenCV example requires cpu")
        cfg=json.loads(Path(path).read_bytes())
        self.ranges=cfg["hsv"]
        self.min_pixels=cfg["min_pixels"]
        self.size=size
        self.names={0:"red region"}
        self.classes={0:cfg["semantic"]}
        self.metadata=dict(id="opencv-red",version=cv2.__version__,settings=cfg)

    def preprocess(self,inputs):
        return cv2.cvtColor(self.prepare(inputs["rgb"]),cv2.COLOR_RGB2HSV)

    def infer(self,hsv):
        mask=np.zeros(hsv.shape[:2],np.uint8)
        for lo,hi in self.ranges:
            mask |= cv2.inRange(hsv,tuple(lo),tuple(hi))
        return cv2.connectedComponentsWithStats(mask,8)[2][1:]

    def postprocess(self,stats,threshold):
        return self.mapped((x,y,x+w,y+h,n/(w*h),0) for x,y,w,h,n in stats if n>=self.min_pixels)


class Yolo(Square):
    def __init__(self,path,device,size):
        import torch
        import ultralytics
        from ultralytics.utils.nms import non_max_suppression
        self.nms=non_max_suppression
        self.torch=torch
        if path.suffix!=".pt":
            raise ValueError("local detection .pt required")
        if device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        self.device=device
        torch.set_num_threads(min(4,torch.get_num_threads()))
        model=ultralytics.YOLO(str(path))
        if model.task!="detect":
            raise ValueError("only object detection supported")
        self.net=model.model.float().to(device).eval()
        if size%int(self.net.stride.max()):
            raise ValueError("size must follow model stride")
        self.size=size
        self.names=model.names
        mapping=path.with_suffix(".classes.json")
        if mapping.exists():
            self.classes={int(k):v for k,v in json.loads(mapping.read_bytes()).items()}
        else:
            coco={"cup":"mug","potted plant":"plant","chair":"seat"}
            self.classes={k:coco[v] for k,v in self.names.items() if v in coco}
        if not self.classes or not self.classes.keys()<=self.names.keys():
            raise ValueError("provide checkpoint.classes.json with valid model indices")
        with path.open("rb") as f:
            sha=hashlib.file_digest(f,"sha256").hexdigest()
        self.metadata=dict(id=path.stem,version=sha,ultralytics=ultralytics.__version__,torch=str(torch.__version__))

    def host_tensor(self,inputs):
        image=self.prepare(inputs["rgb"])
        return self.torch.from_numpy(image).permute(2,0,1).contiguous()[None]

    def transfer(self,tensor):
        return tensor.to(self.device)

    def preprocess(self,inputs):
        return self.transfer(self.host_tensor(inputs)).float().div_(255)

    def infer(self,x):
        with self.torch.inference_mode():
            return self.net(x)

    def postprocess(self,value,threshold):
        with self.torch.inference_mode():
            boxes=self.nms(value,threshold,.7,max_det=100,end2end=getattr(self.net,"end2end",False))
            return self.mapped(boxes[0].cpu().tolist())

    def synchronize(self):
        if self.device=="cuda":
            self.torch.cuda.synchronize()

    def memory(self):
        if self.device=="cuda":
            cuda=self.torch.cuda
            return dict(allocated=cuda.memory_allocated(),peak=cuda.max_memory_allocated(),
                        reserved=cuda.memory_reserved())
        return {}

    def close(self):
        del self.net
        if self.device=="cuda":
            self.torch.cuda.empty_cache()
