"""Calibrated side-hinged appliance preview. No environment, plan labels or truth."""
from dataclasses import dataclass
import re
import cv2
import numpy as np

def language(instruction):
    s=' '.join(re.findall(r'[a-z]+',instruction.lower()))
    if not re.search(r'\bmicrowave\b',s) or not re.search(r'\bopen\b',s):return None
    if re.search(r'\b(close|shut|put|place|not|switch|turn|start|both|push|insert)\b',s):return None
    explicit=set(re.findall(r'\b(left|right) (?:hand|arm)\b',s))
    if len(explicit)>1:return None
    return next(iter(explicit),'free')

@dataclass(frozen=True)
class Ridge:
    x:int
    y:int
    width:int
    left:int
    right:int
    score:float

def regions(rgb):
    if rgb is None or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3:return []
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    h,w=gray.shape
    out=[]
    # Every horizontal cabinet-like edge leads to hypotheses on both sides.
    lines=cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:return []
    for a,y0,b,y1 in lines[:,0]:
        length=abs(b-a)
        if not (.19*w<=length<=.65*w and abs(y0-y1)<.045*length):continue
        l,r=round(min(a,b)),round(max(a,b))
        for sign in [-1,1]:
            y=round((y0+y1)/2+sign*.24*length)
            rad=round(.14*length)
            if y-rad<0 or y+rad>=h:continue
            # Rectify converging verticals against the optical centre.
            dy=np.arange(-rad,rad+1)
            x=np.arange(max(6,round(l+.54*length)),min(w-6,round(l+.94*length)))
            if len(x)==0:continue
            xx=x[None,:]-np.rint((x[None,:]-w/2)*dy[:,None]*.0027).astype(int)
            yy=(y+dy)[:,None]
            if xx.min()<5 or xx.max()+5>=w:continue
            band=gray[yy,xx].astype(float)
            for width in [2,3,4,5]:
                diff=np.minimum(band-gray[yy,xx-width],band-gray[yy,xx+width])
                q=np.quantile(diff,.2,axis=0)
                z=np.median(diff,axis=0)
                # Reject isolated buttons; prefer coherent two-sided ridges over single edges.
                valid=np.where((q>=2)&(z>=4))[0]
                for i in valid:
                    out.append(Ridge(int(x[i]),y,width,l,r,float((q[i]+z[i])*.5*np.sqrt(length))))
    return sorted(out,key=lambda c:-c.score)

def locate(rgb):
    found=regions(rgb)
    if not found:return None
    a=found[0]
    far=[c for c in found if abs(c.x-a.x)>7 or abs(c.y-a.y)>.22*(a.right-a.left)]
    if far and far[0].score>=.88*a.score:return None
    return a
