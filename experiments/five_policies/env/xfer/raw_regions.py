import sensor,shallow
import numpy as np, cv2
from airdive_v3 import groceries
cv2.setNumThreads(1)
def regions(top):
    cam=top.camera;dz=cam.T[2,3]-cam.depth-top.table_z
    valid=(dz>.005)&(dz<.195)
    n,lab,stats,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8))
    found={}
    for k in range(1,n):
        if stats[k,4]<100:continue
        v,u=np.where(lab==k);z=dz[v,u];h=np.quantile(z,.987);cap=z>=h-.006
        xy=((np.c_[u,v]-cam.K[:2,2])[:,::-1]*cam.depth[v,u,None]/cam.K[0,0]+cam.T[:2,3])
        lo,hi=np.quantile(xy,[.013,.987],axis=0)
        rgb=cam.rgb[v,u].astype(float)
        lid=rgb[cap].mean(axis=0)
        name=groceries.describe(h,hi-lo,rgb.mean(axis=0),lid)
        if name:
            found.setdefault(name,[]).append(dict(box=[float((v.min()+v.max())/2),float((u.min()+u.max())/2)],px=len(z),cap=int(cap.sum()),rgb=np.round(lid,3).tolist(),center=((lo+hi)/2).tolist()))
    return found
