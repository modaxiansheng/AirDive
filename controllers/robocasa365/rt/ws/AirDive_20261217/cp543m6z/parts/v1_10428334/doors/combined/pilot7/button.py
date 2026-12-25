"""Find an elevated keypad and its lower left Start key from real shoulder depth."""
import numpy as np
import cv2
from depth import cloud
cv2.setNumThreads(1)
def bounds(v, report):
    c=cloud(v)
    shades=v['rgb'].astype(np.float32)
    # First isolate dark, text-bearing vertical panels using coherent depth.
    eligible=(c[...,0]>.255)&(c[...,0]<.66)&(c[...,2]>1.275)
    mask=(np.max(shades,axis=2)<25)&eligible
    labels=cv2.connectedComponentsWithStats(cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8')))
    bank=report['candidates']=[]
    for j,(col,row,w,h,num) in enumerate(labels[2][1:],1):
        if num<295 or h<36 or w<14 or w>69 or w>h*.82 or num<.34*w*h:continue
        points=c[(labels[1]==j)&mask]
        if len(points)<150:continue
        front=float(np.median(points[:,0]))
        plane=points[abs(points[:,0]-front)<.003]
        if len(plane)<len(points)*.80:continue
        _,ymin,zmin=np.percentile(plane,1,axis=0);_,ymax,zmax=np.percentile(plane,99,axis=0)
        width=float(ymax-ymin)
        if not .061<width<.178 or zmax-zmin<.13:continue
        r=dict(rect=list(map(int,[col,row,w,h])),min_y=ymin,max_y=ymax,bottom=zmin,top=zmax,front=front,plane=len(plane))
        bank.append(r)
    if len(bank)!=1:return None,'not a unique dark panel'
    b=bank[0]
    x,y,z=c.reshape(-1,3).T
    z0=b['bottom'];gap=z-z0
    width=b['max_y']-b['min_y']
    u=(b['max_y']-y)/width
    # A horizontal line of controls with separated left and right legends.
    # Physical y increases to the left. Restrict to the plane to ignore handles.
    valid=(u>.015)&(u<.985)&(gap>.010)&(gap<.097)&(abs(x-b['front'])<.002)
    f=shades.reshape(-1,3);brightness=np.mean(f,axis=1)
    high=valid&(brightness>19)
    centers=[]
    for left,right in ((.015,.453),(.57,.985)):
        choose=high&(u>=left)&(u<=right)
        if not np.any(choose):return None,'key not visible'
        levels=np.arange(.017,.078,.002)
        support=np.array([np.sum(np.clip(brightness[choose]-15,0,65)*(abs(gap[choose]-q)<.008)) for q in levels])
        if support.max()<45:return None,'weak text evidence'
        # Of valid bands start at the lowest row, avoid digits above it.
        on=support>=max(45,.22*support.max())
        first=np.flatnonzero(on)[0]
        end=first+1
        while end<len(on)and on[end]and end-first<11:end+=1
        a=levels[first+np.argmax(support[first:end])]
        m=choose&(abs(gap-a)<.010)
        if np.sum(m)<3:return None,'key support'
        w=np.clip(brightness[m]-16,1,70)
        yy,zz=(float(np.average(b_[m],weights=w))for b_ in [y,z])
        centers.append(dict(y=yy,z=zz,n=int(m.sum()),blue=float(np.max((f[:,2]-f[:,0])[m])),red=float(np.max((f[:,0]-f[:,2])[m]))))
    report.update(centers=centers)
    start,cancel=centers
    if abs(start['z']-cancel['z'])>.014 or start['y']-cancel['y']<.030:return None,'key order unclear'
    if start['red']>12 and start['blue']+4<start['red']:return None,'red warning key'
    p=np.array([b['front'],start['y'],start['z']])
    if abs(p[1])>.46 or not 1.24<p[2]<1.69:return None,'panel outside workspace'
    # Check vertical support and observed clearance of the full closing hand.
    offsets=c.reshape(-1,3)-p
    close=np.linalg.norm(offsets,axis=1)<.016
    if close.sum()<18 or np.ptp(offsets[close,0])>.004:return None,'nonplanar centre'
    n=np.linalg.eigh(np.cov(offsets[close].T))[1][:,0];n*=np.sign(n[0])
    if n[0]<.998:return None,'oblique panel'
    x,y,z=offsets.T
    ridges=(x<-.009)&(x>-.125)&(abs(y)<.135)&(abs(z)<.050)
    report.update(plane_n=n.tolist(),close=int(close.sum()),lip=int(ridges.sum()),
        lateral_mm=float(min(150,np.min(abs(y[ridges]))*1000)) if ridges.any()else None)
    return p,'two lower controls'
