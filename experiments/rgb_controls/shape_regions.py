"""Guarded shape prompts for the RGB region backend, no learned weights."""
from __future__ import annotations

import re
from types import SimpleNamespace

import cv2
import numpy as np
from rgb_regions import RegionSegmenter as _Base

_NEW = re.compile(r"(?:the |a )?(?:(red|blue) t[- ]shaped block|(gold ring|pink ball))")


def _t_quality(mask):
    """Fit two perpendicular bars. Both wings and the central stem must be visible."""
    points = cv2.findNonZero(mask)
    (cx, cy), (w, h), degrees = cv2.minAreaRect(points)
    if min(w,h) < 13 or max(w,h)/min(w,h) > 2.2:
        return 0.
    y,x = np.indices(mask.shape)
    ang = np.radians(degrees)
    u = ((x-cx)*np.cos(ang) + (y-cy)*np.sin(ang)) / w
    v = ((y-cy)*np.cos(ang) - (x-cx)*np.sin(ang)) / h
    mask = mask.astype(bool)
    best = 0.
    for a,b in ((u,v),(-u,-v),(-v,u),(v,-u)):
        a = abs(a)
        wings = mask & (a > .34)
        stem = mask & (b > .16)
        if min(wings.sum(),stem.sum()) < 8:
            continue
        cap = np.quantile(b[wings],.94)
        if not -.39 <= cap <= -.012:
            continue
        for half in (.12,.16,.20,.24,.28):
            template = (a<=.515)&(abs(b)<=.515)&((b<=cap)|(a<=half))
            if (mask & template).sum() < .86 * mask.sum():
                continue
            best = max(best, float((mask & template).sum() / (mask | template).sum()))
    return best if best >= .755 else 0.


def _round_quality(mask, ring):
    contours, tree = cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return 0.
    outline = max(contours,key=cv2.contourArea)
    x,y,w,h = cv2.boundingRect(outline)
    area = cv2.contourArea(outline)
    if min(w,h) < 11 or max(w,h) / min(w,h) > (1.5 if ring else 1.21):
        return 0.
    circularity = 4*np.pi*area / max(1., cv2.arcLength(outline,True)**2)
    if circularity < .76 or not .64 < area/((w-1)*(h-1)) < .86:
        return 0.
    holes = [c for c,t in zip(contours,tree[0]) if t[3]>=0 and cv2.contourArea(c)>.015*area]
    if not ring:
        return float(circularity) if not holes else 0.
    if len(holes)!=1 or not .14 < cv2.contourArea(holes[0])/area < .68:
        return 0.
    hx,hy,hw,hh = cv2.boundingRect(holes[0])
    if max(hw,hh)/min(hw,hh)>1.6 or abs(2*(hx-x)+hw-w)>.15*w or abs(2*(hy-y)+hh-h)>.15*h:
        return 0.
    return float(circularity)


def _shapes(image, hue, kind):
    rgb = cv2.GaussianBlur(cv2.medianBlur(image,3),(3,3),.85)
    r,g,b = cv2.split(rgb.astype(np.int16))
    if kind:
        h,s,v = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
        planes = [((h>=16)&(h<=31)&(s>115)&(v>138)) if kind=='gold ring'
                  else ((h>=148)&(h<=175)&(s>75)&(v>145)&(r-b>8)&(b-g>25))]
    else:
        planes=[]
        if hue!='blue':
            planes.append((r-g>82)&(b-g>-5)&(r>145)&(r-b>42))
        if hue!='red':
            planes.append((b-r>58)&(b-g>75)&(b>145))
    rows,cols=image.shape[:2]
    for plane in planes:
        _,ids,stats,_ = cv2.connectedComponentsWithStats(plane.astype(np.uint8))
        for i,(x,y,w,h,n) in enumerate(stats[1:].tolist(),1):
            if (min(x,y,cols-x-w,rows-y-h)<2 or n<80 or n>.18*rows*cols
                    or w*h> .35*rows*cols or min(w,h)<11):
                continue
            part = (ids[y:y+h,x:x+w]==i).astype(np.uint8)
            quality = _round_quality(part,kind=='gold ring') if kind else _t_quality(part)
            if quality:
                yield quality,[x,y,x+w,y+h],part


class RegionSegmenter(_Base):
    """Preserve the original pixel and text interface. Require one unique shape."""
    def segment(self, color, text_prompt=None, min_score=0., *, point=None):
        match = (_NEW.fullmatch(' '.join(text_prompt.lower().split()))
                 if isinstance(text_prompt,str) and point is None else None)
        if not match:
            return super().segment(color,text_prompt,min_score,point=point)
        image=np.asarray(color)
        if (image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<5
                or np.prod(image.shape[:2])>4096**2 or not 0<=min_score<=1):
            raise ValueError('expected a valid RGB image and threshold')
        mask=np.zeros(image.shape[:2],bool)
        miss=SimpleNamespace(found=False,mask=mask,box=None,score=0.)
        options=_shapes(image,*match.groups())
        candidate=next(options,None)
        if candidate is None or next(options,None) is not None:
            return miss
        score,box,patch=candidate
        if score < min_score:
            return miss
        x,y,x2,y2=box
        mask[y:y2,x:x2]=patch
        return SimpleNamespace(found=True,mask=mask,box=box,score=score)
