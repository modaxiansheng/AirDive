"""RGB-D fallback for high-confidence geometry when appearance did not resolve a skill.

This module sees observations and the ordinary servo interface only. All
dimensions are in metres and refer to the observed local support plane.
"""
import re
import cv2
import numpy as np
from airdive_transfer import bowls as augmented
from airdive_transfer import fixtures as hardware
from airdive_v3 import fixtures, groceries, bowls


def unique(items):
    items=list(items)
    return items[0] if len(items)==1 else None


def package_candidates(top, name):
    cam=top.camera
    dz=cam.T[2,3]-cam.depth-top.table_z
    mask=np.isfinite(dz)&(dz>.005)&(dz<.195)
    for v,u in bowls._components(mask,minimum=100):
        z=dz[v,u]
        h=np.quantile(z,.987)
        cap=z>=h-.006
        if not .09<h<.18 or cap.sum()<10:
            continue
        rays=(np.c_[u,v]-cam.K[:2,2])[:,::-1]
        xy=cam.T[:2,3]+rays*cam.depth[v,u,None]/cam.K[0,0]
        lo,hi=np.quantile(xy,[.013,.987],axis=0)
        size=hi-lo
        a,b=sorted(size)
        p,q=np.quantile(xy[cap],[.02,.98],axis=0)
        c,d=sorted(q-p)
        if name=="bbq sauce":
            if not (.021<a<.04 and .035<b<.055 and .095<h<.127
                    and .017<c<=d<.032 and c>.68*d):
                continue
            centre=(p+q)/2
        elif name=="milk":
            if not (.043<a<=b<.063 and .115<h<.17 and c<.014 and d>.032):
                continue
            # Prefer a single unambiguous ridge. Keep ties unresolved.
            centre=(lo+hi)/2
        else:
            continue
        yield dict(name=name,xy=centre,size=size,height=h)


def package(obs,servo,goals):
    if len(goals)!=1 or goals[0] not in ("bbq sauce","milk"):
        return False
    top=groceries.overhead(servo.env,obs)
    neighbors=groceries.detect(top)
    basket=neighbors.get("basket")
    candidates=list(package_candidates(top,goals[0]))
    source=unique(candidates)
    if not basket or source is None:
        return False
    for attempt in range(2):
        if servo.done or groceries.carry(servo,source,basket,obs.table_z,np.zeros(2),attempt,neighbors.values()):
            break
    return True


def planar_packet(xyz):
    z=xyz[...,2]
    for points,c,size in fixtures._parts(xyz,(z>.007)&(z<.037),50):
        top=np.quantile(points[:,2],.985)
        if not (.063<size[0]<.095 and .031<size[1]<.05 and .012<top<.031):
            continue
        cap=points[points[:,2]>top-.003,:2]
        if len(cap)<40:continue
        hull=cv2.convexHull(cap.astype(np.float32))
        if cv2.contourArea(hull)<.75*size[0]*size[1]:continue
        lo,hi=np.quantile(cap,[.01,.99],axis=0)
        yield np.r_[(lo+hi)/2,max(top-.007,.012)]


def raised_shelf(xyz):
    z=xyz[...,2]
    for pts,center,(dx,dy,dz) in fixtures._parts(xyz,(z>.20)&(z<.38),140):
        if .21<dx<.36 and .08<dy<.18 and .05<dz<.135:
            yield center


def carry(servo,src,dst,noun):
    start=src.copy()
    end=dst.copy()
    high=max(start[2]+.12,end[2]+.055)
    move=fixtures._move
    move(servo,start+[0,0,.115],1,'above '+noun)
    move(servo,start,1,'lower to '+noun,tolerance=.003)
    move(servo,start,0,'pinch '+noun,dwell=12)
    move(servo,[*start[:2],high],0,'raise '+noun)
    if servo.done:return True
    if servo.env.proprio()['right'].opening<.11:
        move(servo,[*start[:2],high],1,'empty grip')
        return True
    move(servo,[*end[:2],high],0,'over support')
    move(servo,end,0,'place '+noun)
    move(servo,end,1,'release '+noun,dwell=10)
    move(servo,[*end[:2],high],1,'clear support')
    return True


def slide(servo,src,dst,table):
    v=np.sign(dst[1]-src[1])
    if not v or abs(dst[1]-src[1])<.08:return False
    start=np.r_[src[0],src[1]-.078*v,table+.012]
    stop=start.copy()
    stop[1]=dst[1]-.065*v
    move=fixtures._move
    move(servo,start+[0,0,.16],0,'flank plate',np.pi/2,pitch=-.55*v)
    move(servo,start,0,'touch table',np.pi/2,pitch=-.55*v,tolerance=.004,limit=16)
    for p in np.linspace(start,stop,9)[1:]:
        move(servo,p,0,'slide plate',np.pi/2,pitch=-.55*v,tolerance=.005,limit=7)
    if not servo.done:
        move(servo,stop+[0,0,.125],0,'clear plate',np.pi/2)
        edge=np.r_[src[0]+.095,dst[1],start[2]]
        move(servo,edge+[0,0,.1],0,'circle plate')
        move(servo,edge,0,'lower behind plate')
        for x in np.linspace(edge[0],dst[0]+.20,8)[1:]:
            move(servo,[x,edge[1],edge[2]],0,'align plate',limit=8)
    return True


def handle(obs,servo,text):
    text=' '.join(text.lower().split())
    if servo.done or re.search(r"\b(?:not|never|instead|except|without|avoid|either|or)\b|n['’]t\b",text):
        return False
    if 'basket' in text:
        return package(obs,servo,groceries.items(text))
    if not any(w in text for w in ('stove','rack','bowl')):return False
    z=obs.table_z
    up=np.r_[0.,0.,z]
    if 'bottle' in text and 'rack' in text:
        xyz,_=fixtures._scene(obs)
        neck=hardware._neck(xyz)
        shelf=unique(raised_shelf(xyz))
        if neck is None or shelf is None:return False
        return carry(servo,neck+up,shelf+up+[0.,0.,neck[2]+.012],'bottle')
    if 'cream cheese' in text and 'bowl' in text:
        packet=unique(planar_packet(fixtures._scene(obs)[0]))
        scene=bowls.locate(obs)
        augmented._augment(scene,obs,'bowl')
        rim=unique(scene['bowl'])
        if packet is None or rim is None:return False
        return carry(servo,packet+up,rim+[0,0,packet[2]+.012],'packet')
    if 'push' in text and 'plate' in text and 'stove' in text:
        scene=bowls.locate(obs)
        if not scene['stove']:augmented._augment(scene,obs,'stove')
        src=unique(scene['plate'])
        dst=unique(scene['stove'])
        if src is None or dst is None:return False
        return slide(servo,src,dst,z)
    return False
