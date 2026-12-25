"""Locate paired circular legends from visible angular support in a rectified wrist image."""
import numpy as np
import cv2
if __name__=="__main__":
 import sys;sys.path.insert(1,"core")
from rectify import read,mono
def circles(v,w,r,proof):
    if len(r.get('planes',[]))!=1:return []
    b=r['planes'][0]
    center=np.array([b['front'],.5*(b['left']+b['right']),b['bottom']+.072])
    if not .09<b['left']-b['right']<.17:return []
    rgb,uv=read(v,w,center,.065,.056,.048,.001)
    gray=mono(rgb)
    valid=(uv.min(-1)>1)&(uv.max(-1)<254)
    high=(gray>np.clip(b['shade']+30,45,83))&valid
    points=np.argwhere(high)
    if len(points)<60 or len(points)>2000:return []
    distance=cv2.distanceTransform((~high).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    # Build a single score per arc sector to prevent bright text from outweighing a rim.
    bank=[]
    angle=np.arange(48)*(2*np.pi/48)
    yy,xx=np.meshgrid(np.arange(17,85),np.r_[17:50,80:114])
    x0=xx.ravel();y0=yy.ravel()
    for radius in range(12,19):
        us=np.clip(np.rint(x0[:,None]+radius*np.cos(angle)).astype(int),0,distance.shape[1]-1)
        vs=np.clip(np.rint(y0[:,None]+radius*np.sin(angle)).astype(int),0,distance.shape[0]-1)
        d=distance[vs,us]
        score=(np.maximum(0.,2.5-d)/2.5).sum(1)
        hits=(d<=1.5).reshape(len(d),8,6).sum(2)
        score[(hits>0).sum(1)<6]=0
        score[(hits>=3).sum(1)<4]=0
        for j in np.r_[np.argsort(-score*(x0<65))[:3],np.argsort(-score*(x0>65))[:3]]:
            if score[j]>=17:bank.append((float(score[j]),int(x0[j]),int(y0[j]),radius))
    chosen=[]
    for score,u,y,radius in sorted(bank,reverse=True):
        if any(np.hypot(u-a,y-b)<.7*radius for _,a,b,_ in chosen):continue
        chosen.append((score,u,y,radius))
    proof['rings']=chosen
    pairs=[(a,b)for a in chosen for b in chosen if 34<b[1]-a[1]<72 and abs(b[2]-a[2])<=4 and abs(b[3]-a[3])<=2 and a[1]<65<b[1]]
    pairs=sorted(pairs,key=lambda pair:pair[0][0]+pair[1][0],reverse=True)
    if not pairs:return []
    chosen=pairs[0]
    proof['paired']=len(pairs)
    if len(pairs)>1 and sum(v[0]for v in chosen)<sum(v[0]for v in pairs[1])*1.10:return []
    if min(v[0]for v in chosen)<21:return []
    pts=[center-np.array([0.,(u-.065/.001)*.001,(j-.056/.001)*.001]) for vote,u,j,rad in chosen]
    if abs(pts[0][2]-pts[1][2])>.005 or not .034<abs(pts[0][1]-pts[1][1])<.072 or abs(chosen[0][-1]-chosen[1][-1])>2:return []
    return pts
if __name__=='__main__':
 from ring_test import trials
 for k,v,w,r in trials():
    m={};ps=circles(v,w,r,m);print(k,m)
    for p in sorted(ps,key=lambda t:-t[1]):
        img,u=read(v,w,p,.011,.005,.005,.0005)
        a=mono(img)
        print(p,np.round([u.min(),u.max()],1))
        for row in a:print(''.join(" .:=+*%#@"[int(np.clip((e-24)//19,0,8))]for e in row))

def original(v,w,points,proof):
    """Start vs Stop. Start ends on the baseline while the p descends on Stop."""
    if len(points)!=2:return None
    evidence=[]
    for q in points:
        rgb,u=read(v,w,q,.011,.005,.005,.0005)
        if u.min()<1 or u.max()>254 or not np.isfinite(u).all()or np.max(np.ptp(rgb.astype(float),axis=2))>18:return None
        field=mono(rgb)
        background=float(np.percentile(field,20))
        ink=np.maximum(field-background-15,0)
        if ink.sum()<4000:return None
        desc=float(ink[15:,22:].sum()/ink.sum())
        widths=[]
        for level in (48,68):
            rows,cols=np.where(field>background+level)
            if len(rows)<26 or not (8<=np.ptp(rows)<=17 and 24<=np.ptp(cols)<=37):return None
            widths.append(int(np.ptp(cols)))
        evidence.append(dict(desc=desc,widths=widths,ink=int(ink.sum())))
    proof['descenders']=evidence
    k=int(evidence[1]['desc']<evidence[0]['desc'])
    s,t=evidence[k],evidence[1-k]
    if s['desc']+.018>t['desc'] or s['desc']>.70*t['desc']:return None
    if min(x-y for x,y in zip(s['widths'],t['widths']))<1:return None
    return k


def select(v,w,points,proof):
    choice=original(v,w,points,proof)
    if choice is not None:return choice
    if len(proof.get('descenders',[]))!=2:return
    from relative35 import choose
    return choose(v,w,points,proof)
