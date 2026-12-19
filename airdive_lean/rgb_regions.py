"""Bounded RGB region proposals for colour, spatial and point prompts.

Only the current image is used. Scores are geometric quality estimates, not
calibrated probabilities. An unsupported phrase produces an explicit miss.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import threading
from types import SimpleNamespace

import cv2
import numpy as np


@dataclass
class _Region:
    colour: str
    box: tuple
    bitmap: np.ndarray
    area: int
    aspect: float
    fill: float
    solidity: float
    center: tuple

    def includes(self, row, col):
        x, y, x2, y2 = self.box
        return x <= col < x2 and y <= row < y2 and self.bitmap[row-y, col-x]


def _components(colour, plane, radius=1):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius*2+1,)*2)
    plane = cv2.morphologyEx(plane.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    n, ids, stats, centers = cv2.connectedComponentsWithStats(plane)
    rows, cols = plane.shape
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (area < max(24, .00011*plane.size) or area > .32*plane.size
                or min(x, y, cols-x-w, rows-y-h) <= 0 or min(w,h)<4):
            continue
        patch = ids[y:y+h, x:x+w] == i
        points = cv2.findNonZero(patch.astype(np.uint8))
        _, (a,b), _ = cv2.minAreaRect(points)
        length, width = max(a,b)+1., min(a,b)+1.
        hull = cv2.contourArea(cv2.convexHull(points)) + length + width - 1.
        if hull < 1.:
            continue
        yield _Region(colour, (int(x),int(y),int(x+w),int(y+h)), patch, int(area),
                      length/width, min(area/(length*width),1.), min(area/hull,1.),
                      tuple(map(float,centers[i])))


def _planes(image):
    clean = cv2.GaussianBlur(cv2.medianBlur(image,3), (5,5), 1.1)
    h, s, v = cv2.split(cv2.cvtColor(clean, cv2.COLOR_RGB2HSV))
    r, g, b = cv2.split(clean.astype(np.int16))
    strong = (s > 90) & (v > 82)
    return {
        'red': strong & ((h <= 6) | (h >= 173)) & (r-g>53),
        'orange': strong & (h > 6) & (h < 20) & (v>166) & (r-g>52),
        'yellow': (s>86) & (v>110) & (h>=20) & (h<=36),
        'green': (s>65) & (v>45) & (h>36) & (h<88),
        'sky': (s>63) & (v>118) & (g>103) & (h>=85) & (h<114),
        'blue': (s>77) & (v>54) & (h>=88) & (h<131),
        'purple': strong & (h>=131) & (h<148),
        'pink': strong & (h>=148) & (h<173),
        'white': (s<70) & (v>161),
        'black': (v<76) & (r-g<22),
        'gray': (s<49) & (v>=76) & (v<=161),
        'beige': (h>=8) & (h<=28) & (v>177) & (s>21) & (s<93),
        'brown': (h>=6) & (h<20) & (s>100) & (v>=75) & (v<166),
        'cap': (r>208) & (r-g>82) & (g-b<74) & (g<141),
        'cream': (v>171) & (s<85) & (r>b+10),
    }


def _cube_planes(image):
    # Preserve low-saturation wood grain while suppressing bright render speckles.
    clean = cv2.GaussianBlur(cv2.medianBlur(image, 5), (5,5), 1.)
    h, s, v = cv2.split(cv2.cvtColor(clean, cv2.COLOR_RGB2HSV))
    r, g, b = cv2.split(clean.astype(np.int16))
    return {
        'brown': (r>174)&(g>134)&(r-b>38)&(g-b>18)&(h>=11)&(h<=23)&(s>56),
        'beige': (r>183)&(g>148)&(b>115)&(h>=12)&(h<=28)&(s>15)&(s<=70),
        'white': (s<28)&(v>180),
        'pink': (b-g>15)&(r-g>30)&(r>90)&(b>62),
        'gray': (v>55)&(v<159)&(s<72),
    }


def _parse(text):
    words = re.findall('[a-z]+', text.lower())
    aliases = {'grey':'gray','magenta':'pink','wooden':'brown','leftmost':'left',
               'rightmost':'right','center':'middle','centre':'middle',
               'straightedge':'ruler','bar':'ruler','block':'cube','device':'box',
               'object':'box','camera':'box','wristwatch':'watch','smartwatch':'watch',
               'bracelet':'watch','animal':'doll','tank':'car','bus':'car'}
    words = [aliases.get(w,w) for w in words]
    kinds = {'cube','bowl','cup','button','ruler','pen','box','watch','car','doll'}
    colours = {'red','orange','yellow','green','blue','purple','pink','gray','white','black','brown','beige'}
    extra = {'the','an','a','on','in','small','toy','long','thin','with','edges','round','empty',
             'rectangular','upside','down','light','race','rabbit','plush','stuffed','silver','set','square'}
    sides = {'left','right','middle'}
    if 'set' in words and 'square' in words:
        words.append('ruler')
    if 'plush' in words and 'toy' in words:
        words.append('doll')
    found, hues, side = [set(words)&s for s in (kinds,colours,sides)]
    if set(words)-kinds-colours-extra-sides or len(found)!=1 or len(hues)>1 or len(side)>1:
        return None
    kind = found.pop()
    hue = next(iter(hues), None)
    if kind == 'ruler' and 'edges' in words:
        hue = 'white'
    return kind, hue, next(iter(side), None)


def _eligible(p, kind, pixels):
    a, f, q, portion = p.aspect, p.fill, p.solidity, p.area/pixels
    if kind == 'cube':
        return a<1.89 and f>.60 and q>.77 and .00022<portion<.08
    if kind == 'button':
        return a<1.7 and .55<f<.91 and q>.81 and .00045<portion<.06
    if kind == 'cup':
        return a<2.1 and f>.38 and q>.48 and portion>.001
    if kind == 'bowl':
        return 1.01<a<2.4 and .61<f<.865 and q>.82 and portion>.002
    if kind == 'ruler':
        return a>4. and f>.56 and q>.66 and portion>.001
    if kind == 'pen':
        return a>(5.0 if p.colour=='white' else 4.2) and f>.42 and portion<.06
    if kind == 'box':
        return 1.03<a<2.65 and f>.67 and q>.77 and .00075<portion<.10
    if kind == 'car':
        return 1.15<a<2.65 and f>.40 and q>.61 and .00068<portion<.022
    if kind == 'watch':
        return a<2.1 and .16<f<.70 and .20<q<.79 and .00032<portion<.05
    return False


_DEFAULT = {'ruler':['white'],'bowl':['white'],'box':['black'],'pen':['black','white'],
            'car':['yellow','red','sky'],'watch':['green','black'],'button':['cap','blue']}


class RegionSegmenter:
    """One cached frame, immutable input, fresh output masks and no model calls."""
    def __init__(self):
        self._image = None
        self._lock = threading.Lock()

    def _regions(self, hue):
        if hue not in self._cache:
            self._cache[hue] = list(_components(hue,self._planes[hue],2 if hue=='green' else 1))
        return self._cache[hue]

    def _objects(self, kind, hue):
        if kind == 'cube' and hue in ('brown','beige','white','pink','gray'):
            if self._cube is None:
                self._cube = _cube_planes(self._image)
            key = 'cube_' + hue
            if key not in self._cache:
                self._cache[key] = [p for p in _components(hue,self._cube[hue])
                                    if _eligible(p,kind,self._size) and p.area > .00040*self._size]
            if self._cache[key] or hue in ('gray','white','brown','beige'):
                return self._cache[key]
        if kind == 'button' and hue == 'red':
            hue = 'cap'
        if kind == 'car' and hue=='blue':
            hue = 'sky'
        if kind == 'doll':
            # Pair a pale plush head with an adjacent patch of coloured clothing.
            if hue is not None:
                return []
            out=[]
            for p in self._regions('cream'):
                if p.aspect>1.85 or p.area<.0006*self._size or p.fill<.42:
                    continue
                for shirt in self._regions('blue'):
                    if shirt.area>.00015*self._size and .35<math.dist(p.center,shirt.center)/math.sqrt(p.area)<1.85:
                        out.append(p)
                        break
            return out
        hues = [hue] if hue else _DEFAULT.get(kind, [h for h in self._planes if h not in ('cap','cream')])
        options = [p for h in hues for p in self._regions(h) if _eligible(p,kind,self._size)]
        if kind=='watch':
            # Exclude dark shadows on clothing and prefer annular components.
            options = [p for p in options if p.colour=='green' or
                       (p.aspect<1.8 and p.solidity<.70 and
                        not any(math.dist(p.center, b.center)<math.sqrt(b.area)
                                for b in self._regions('blue')))]
        return options

    def segment(self, color, text_prompt=None, min_score=0., *, point=None):
        """Return the best supported region, or found=False for a miss."""
        image = np.asarray(color)
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<5:
            raise ValueError('expected uint8 RGB')
        rows,cols = image.shape[:2]
        if rows*cols>4096**2 or not 0.<=min_score<=1.:
            raise ValueError('unsupported image size or threshold')
        mask = np.zeros((rows,cols),bool)
        miss = SimpleNamespace(found=False,mask=mask,box=None,score=0.)
        if (point is None)==(text_prompt is None):
            return miss
        if point is None:
            if not isinstance(text_prompt,str) or not (parsed:=_parse(text_prompt)):
                return miss
            kind,hue,side=parsed
        else:
            if (not isinstance(point,(tuple,list,np.ndarray)) or np.shape(point)!=(2,)
                    or not all(isinstance(n,(int,np.integer)) for n in point)):
                return miss
            row,col=point
            if not (0<=row<rows and 0<=col<cols):
                return miss
        with self._lock:
            if not np.array_equal(image,self._image):
                self._planes=_planes(image)
                self._cache={}
                self._cube=None
                self._image=image.copy()
                self._size=rows*cols
            if point is None:
                options=self._objects(kind,hue)
            else:
                options=[p for k in self._planes for p in self._regions(k)
                         if p.includes(row,col) and p.solidity>.45 and p.area<.18*self._size]
                kind,hue,side='point',None,None
            if not options:
                return miss
            def quality(p):
                regularity = p.solidity
                if kind in ('button','cup','bowl'):
                    regularity *= max(0.,1.-abs(p.fill-.785))
                if kind=='watch' and p.colour=='green':
                    regularity = min(1.,.38 + p.solidity)
                if kind=='pen':
                    regularity = min(1.,p.aspect/9.)*p.solidity
                return .55*regularity + .34*min(1.,p.area/(self._size*.002)) + .08
            if side and len(options)==1 and side!='middle':
                if (options[0].center[0] < cols/2.) != (side=='left'):
                    return miss
            if side=='left':
                pick=min(options,key=lambda p:p.center[0])
            elif side=='right':
                pick=max(options,key=lambda p:p.center[0])
            elif side=='middle':
                if len(options)==3:
                    pick=sorted(options,key=lambda p:p.center[0])[1]
                else:
                    pick=min(options,key=lambda p:abs(p.center[0]-cols/2.))
                    if abs(pick.center[0]-cols/2.) > .14*cols:
                        return miss
            else:
                pick=max(options,key=quality)
            score=quality(pick)
            if score<min_score:
                return miss
            x,y,x2,y2=pick.box
            mask[y:y2,x:x2]=pick.bitmap
            return SimpleNamespace(found=True,mask=mask,box=list(pick.box),score=float(score))
