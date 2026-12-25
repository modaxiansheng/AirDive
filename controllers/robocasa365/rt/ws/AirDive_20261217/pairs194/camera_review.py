"""Offline camera-centering proposal. A returned height permits a second view only."""
import numpy as np
import cv2
from airdive.geometry import crop

def horizontal(frame):
    pts,valid=crop(frame,(0,0,1000,1000))
    dx=pts[1:-1,2:]-pts[1:-1,:-2]
    dy=pts[2:,1:-1]-pts[:-2,1:-1]
    normal=np.cross(dx,dy)
    length=np.linalg.norm(normal,axis=2)
    surface=valid[1:-1,1:-1].copy()
    surface&=valid[1:-1,:-2]&valid[1:-1,2:]&valid[2:,1:-1]&valid[:-2,1:-1]
    surface&=(length>1e-8)&(abs(normal[:,:,2])>.995*length)
    surface&=(np.linalg.norm(dx,axis=2)<.045)&(np.linalg.norm(dy,axis=2)<.045)
    return pts,np.pad(surface,1)

def replacement_height(xyz,level,hand,estimated_z,*,has_handle,used_extra_view):
    """Return None unless a broad, nearby horizontal layer contradicts a high anchor."""
    hand=np.asarray(hand,dtype=float)
    if has_handle or used_extra_view or hand.shape!=(3,) or not np.all(np.isfinite(hand)):return None
    if not np.isfinite(estimated_z) or estimated_z<=hand[2]+.05:return None
    z=xyz[:,:,2]
    valid=level&np.all(np.isfinite(xyz),axis=-1)&(z<hand[2]-.05)
    valid&=np.linalg.norm(xyz-hand,axis=2)<.90
    if valid.sum()<max(50,.02*z.size):return None
    quantized,counts=np.unique(np.rint(z[valid]/.005),return_counts=True)
    considered=[]
    proposals=[]
    for idx in np.argsort(counts)[::-1]:
        h=quantized[idx]*.005
        if any(abs(h-q)<.012 for q in considered):continue
        considered.append(h)
        high=valid&(abs(z-h)<.006)
        if high.sum()<max(50,.02*z.size):continue
        count,labels,stats,_=cv2.connectedComponentsWithStats(high.astype('uint8'))
        for k in range(1,count):
            if stats[k,cv2.CC_STAT_AREA]<max(50,.02*z.size):continue
            cloud=xyz[labels==k]
            delta=cloud[:,:2]-np.median(cloud[:,:2],axis=0)
            spread=np.sqrt(np.maximum(0,np.linalg.eigvalsh(np.cov(delta.T))))
            if spread[0]<.025 or spread[1]<.070:continue
            proposals.append((float(np.median(cloud[:,2])),int(len(cloud))))
    if len(proposals)!=1:return None
    return proposals[0]

def propose(frame,hand,estimated_z,*,has_handle,used_extra_view):
    return replacement_height(*horizontal(frame),hand,estimated_z,has_handle=has_handle,used_extra_view=used_extra_view)


from airdive.planner import PlanningError

def border_evidence(frame,base,basis):
    """Check edge fragments before full-component filtering. Never infer uniqueness by removing partial bars."""
    world,valid=crop(frame,(0,0,1000,1000))
    x,y,z=((world-base)@basis).transpose(2,0,1)
    workspace=valid&(x>0)&(x<.9)&(z<-.01)&(z>-.6)
    h,w=x.shape
    for edge in (valid[:,0],valid[:,-1],valid[0],valid[-1]):
        if np.any(np.convolve((~edge).astype(int),np.ones(3,dtype=int),"valid")>=3):
            raise PlanningError("depth missing at field edge")
    raised=np.zeros_like(valid,dtype=int)
    clearance=np.zeros_like(x)
    for k in (3,5,9,14,20,28):
        if k*2>=h:break
        middle=x[k:-k]
        a,b=x[:-2*k]-middle,x[2*k:]-middle
        support=(valid[:-2*k]&workspace[k:-k]&valid[2*k:]&
                 (a>.011)&(b>.011)&(a<.10)&(b<.10)&(abs(a-b)<.035))
        raised[k:-k]+=support
        clearance[k:-k]=np.maximum(clearance[k:-k],np.where(support,np.minimum(a,b),0.))
    # A single clipped column can lack the aspect ratio and area of a full handle.
    n,labels,stats,_=cv2.connectedComponentsWithStats(raised.astype(np.uint8))
    fragments=[]
    for i in range(1,n):
        u,v,dx,dy,count=stats[i]
        if count>=3 and (u<2 or u+dx>=w-1):
            strip=labels==i
            # Require front protrusion compatible with the same two-finger clearance
            # as full bars. Isolated panel seams and continuous shelf borders lack it.
            thickness=np.ptp(np.quantile(z[strip],[.03,.97]))
            if (np.max(raised[strip])>=2 and np.max(clearance[strip])>.5*thickness+.014):
                fragments.append(np.median(world[strip],axis=0))
    for flip in (False,True):
        axis=x[::-1] if flip else x
        ok=valid[::-1] if flip else valid
        pts=world[::-1] if flip else world
        edge=np.zeros(w,dtype=int)
        for k in (3,5,9,14,20,28):
            if k>=h:break
            delta=axis[k]-axis[0]
            edge+=ok[0]&ok[k]&(delta>.014)&(delta<.10)
        edge=(edge>=2)&(axis[0]>0)&(axis[0]<.90)
        spans=np.nonzero(np.diff(np.r_[0,edge.astype(int),0]))[0].reshape(-1,2)
        for left,right in spans:
            if right-left>=10:fragments.append(np.median(pts[0,left:right],axis=0))
    return fragments


