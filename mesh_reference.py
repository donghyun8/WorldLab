"""Independent rasterization for verification only."""
import base64
import numpy as np

def raster(triangles, width, height, snap=True, *, coverage_xy=None):
    # Camera at (.125, -.25, .75), +X forward. Input vertices in Godot world.
    z = -.125-triangles[:, :, 2]
    xy = np.stack((triangles[:, :, 0]-.25, .75-triangles[:, :, 1]), -1)
    xy = xy * height/z[...,None] + [width/2,height/2]
    # Optional separate screen positions for hardware coverage rules.
    # Keep the unsnapped float64 projection for reciprocal-depth interpolation.
    screen = xy if coverage_xy is None else coverage_xy.astype(float)
    grid = np.rint(screen*256)/256 if snap else xy
    out = np.full((height,width), np.inf)
    low = np.maximum(np.ceil(grid.min(axis=1)-.5).astype(int),0)
    high = np.minimum(np.floor(grid.max(axis=1)-.5).astype(int)+1,[width,height])
    area = np.linalg.det(np.concatenate((grid,np.ones((*z.shape,1))),axis=-1))
    for i in np.flatnonzero((area>0)&(high>low).all(axis=1)):
        x0,y0 = low[i]
        x1,y1 = high[i]
        x,y = np.arange(x0,x1)+.5,np.arange(y0,y1)[:,None]+.5
        inside = np.ones((y1-y0,x1-x0),bool)
        for j in range(3):
            a,b = grid[i,j-1]
            dx,dy = grid[i,j]-grid[i,j-1]
            side = dx*(y-b)-dy*(x-a)
            inside &= (side>=0 if dy<0 or (dy==0 and dx>0) else side>0)
        if not inside.any():
            continue
        coeff = np.linalg.solve(np.column_stack((xy[i], np.ones(3))), 1/z[i])
        candidate = 1/(coeff[0]*x+coeff[1]*y+coeff[2])
        block = out[y0:y1,x0:x1]
        np.minimum(block,candidate,out=block,where=inside)
    return out


def reference(cfg, geometry, size, snap=True):
    w,h = size
    rgb = np.zeros((h,w,3),np.uint8)
    ids = np.zeros((h,w),np.uint16)
    z = np.full((h,w),np.inf)
    for o in cfg["objects"]:
        t = np.frombuffer(base64.b64decode(geometry[o["id"]]),"<f4").reshape(-1,3,3).astype(float)
        x,y,q = o["position_m"]
        assert o["quat_xyzw"] == [0,0,0,1] or o["id"]=="ramp"
        if o["id"]=="ramp":
            t = t @ np.array([[1,0,0],[0,.28,-.96],[0,.96,.28]]).T
        depth = raster(t+[-y,q,-x],w,h,snap)
        front = depth < z
        ids[front] = o["instance_id"]
        rgb[front] = list(bytes.fromhex(o["color"]))
        z[front] = depth[front]
    z[ids==0] = 0
    return ids,rgb,z


