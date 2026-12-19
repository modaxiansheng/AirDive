"""Separate visible tabletop roles using a calibrated axial depth image.

Only observation fields (RGB, depth, K, T, table_z, instruction, arm tips)
are used. No model inference, simulator access, task IDs, scores or actuation.
All coordinates are either normalized XYXY / 1000 or world metres.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math
import re

import cv2
import numpy as np


class Decline(ValueError):
    """No defensible assignment in this view."""


def require(ok, why):
    if not ok:
        raise Decline(why)


def attr(s, key):
    return s[key] if isinstance(s, dict) else getattr(s, key)


@dataclass(frozen=True)
class Region:
    box: tuple
    xy: tuple
    z: float           # upper quantile above the table (metres)
    dims: tuple        # robust horizontal extent (short, long)
    color: str
    n: int
    rim: bool
    joined: bool
    fit: str
    spread: float | None
    top_width: float | None
    body_width: float | None

    def serial(self):
        return vars(self).copy()


def separate(a, b):
    return a[2] <= b[0] or a[3] <= b[1] or a[0] >= b[2] or a[1] >= b[3]


def mode_color(rgb):
    # Ignore very dark returns and blown-out, low-saturation ray-tracer noise.
    hsv = cv2.cvtColor(rgb[None, :, :], cv2.COLOR_RGB2HSV)[0]
    hue, sat, val = hsv.T
    valid = (sat >= 70) & (val >= 42)
    n = np.count_nonzero(valid)
    if n < max(10, .13 * len(rgb)):
        return 'unknown'
    hue = hue[valid]
    votes = {'red': (hue < 10) | (hue >= 170), 'yellow': (hue >= 20) & (hue < 37),
             'green': (hue >= 37) & (hue <= 89), 'blue': (hue >= 97) & (hue <= 136),
             'orange': (hue >= 10) & (hue < 20), 'purple': (hue > 136) & (hue < 170)}
    for key, mask in votes.items():
        if np.count_nonzero(mask) > .52 * n:
            return key
    return 'unknown'


def view(obs):
    cam = attr(obs, 'camera')
    d = np.asarray(attr(cam, 'depth'), dtype=np.float32)
    rgb = np.asarray(attr(cam, 'rgb'))
    k, t = [np.asarray(attr(cam, key), dtype=float) for key in ('K', 'T')]
    table = float(attr(obs, 'table_z'))
    require(d.ndim == 2 and 0 < d.size <= 2048**2 and rgb.shape == (*d.shape, 3)
            and rgb.dtype == np.uint8, 'bad registered RGB-D')
    require(k.shape == (3, 3) and t.shape == (4, 4)
            and np.isfinite(np.r_[k.ravel(), t.ravel(), table]).all()
            and min(k[0, 0], k[1, 1]) > 0 and abs(np.linalg.det(k)) > 1e-6
            and np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-4),
            'bad calibration')
    h, w = d.shape
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    a = (t[:3, :3] @ np.linalg.inv(k)).astype(np.float32)
    good = np.isfinite(d) & (d > 0)
    z = np.where(good, d, 0.)
    u, v, height = [z * (a[i, 0]*x + a[i, 1]*y + a[i, 2]) + float(t[i, 3])
                    for i in range(3)]
    height -= table
    require(np.count_nonzero(good & (np.abs(height) < .002)) >= .03*d.size,
            'no visible calibrated tabletop')
    fg = good & (height > .005) & (height < .35)
    for arm in attr(obs, 'arms').values():
        p = np.asarray(attr(arm, 'xyz'), dtype=float)
        require(p.shape == (3,) and np.isfinite(p).all(), 'bad arm observation')
        near = (u-p[0])**2 + (v-p[1])**2 < .122**2
        fg &= ~(near & (height > p[2] - table - .031))
    return u, v, height, fg, rgb


def join_fragments(parts):
    """Reconnect a broken contour only across a small 3-D gap, without filling pixels."""
    for i, piece in enumerate(parts):
        if piece is None or len(piece) > 256:
            continue
        choices = []
        for j, other in enumerate(parts):
            if i == j or other is None or len(other) > 256:
                continue
            if np.any(np.minimum(piece[:, :2].max(0), other[:, :2].max(0)) <
                      np.maximum(piece[:, :2].min(0), other[:, :2].min(0)) - 12):
                continue
            # Require overlapping projected spans on at least one dimension.
            r = np.minimum(piece[:, :2].max(0), other[:, :2].max(0))
            l = np.maximum(piece[:, :2].min(0), other[:, :2].min(0))
            if np.max(r-l) < 4:
                continue
            d = np.sum((piece[:, None, 2:] - other[None, :, 2:])**2, axis=2)
            if d.min() < .006**2 and np.count_nonzero(d < .010**2) >= 3:
                choices.append(j)
        if len(choices) == 1:
            j = choices[0]
            parts[i] = np.concatenate((piece, parts[j]))
            parts[j] = None
            yield parts[i], True
            parts[i] = None
    for part in parts:
        if part is not None:
            yield part, False


def flat_top(xy, z, top, initial):
    """Compare the outline of two narrow top slices, independently of colour.

    The spread is internal fit sensitivity, never a bound on calibration error.
    For a round top, the mid-body diameter assumes an axisymmetric sidewall.
    """
    fallback = (initial, 'quantile', None, None, None)
    fits = []
    for dz in (.0015, .0025):
        pts = np.ascontiguousarray(xy[z > top-dz], dtype=np.float32)
        if len(pts) < 36:
            return fallback
        hull = cv2.convexHull(pts)
        area = cv2.contourArea(hull)
        (x,y), (a,b), _ = cv2.minAreaRect(hull)
        # OpenCV adds a fixed epsilon in the input units. Use millimetres here.
        center, radius = cv2.minEnclosingCircle(hull*1000.)
        radius *= .001
        if min(a,b) < .009 or min(a,b) < .75*max(a,b):
            return fallback
        if area >= .86*math.pi*radius**2:
            fits.append(('circle',np.asarray(center)*.001,2*radius))
        elif area >= .87*a*b:
            fits.append(('rectangle',np.array([x,y]),min(a,b)))
        else:
            return fallback
    tag,p,d = fits[0]
    other,q,e = fits[1]
    spread = float(np.linalg.norm(p-q))
    center = .5*(p+q)
    if tag != other or spread > .0025 or abs(d-e) > .004 or np.linalg.norm(initial-center) > .008:
        return fallback
    width = None
    if tag == 'circle':
        side = xy[np.abs(z - .5*top) < .055*top]
        if len(side) >= 12:
            width = 2*float(np.quantile(np.linalg.norm(side-center,axis=1),.75))
    return center,tag,spread,.5*(d+e),width


def regions(obs):
    u, v, height, fg, rgb = view(obs)
    h, w = fg.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg.astype('uint8'))
    keep = np.flatnonzero(stats[1:, 4] >= 36) + 1
    require(len(keep) <= 40, 'fragmented observation')
    parts = []
    for i in keep:
        a, b, dx, dy, count = map(int, stats[i])
        if min(a, b, w-a-dx, h-b-dy) < 2 or min(dx, dy) < 3:
            continue
        y, x = np.nonzero(lab[b:b+dy, a:a+dx] == i)
        x, y = x+a, y+b
        parts.append(np.stack((x, y, u[y, x], v[y, x], height[y, x]), axis=1))
    out = []
    for samples, joined in join_fragments(parts):
        x, y = samples[:, :2].astype(int).T
        xy = samples[:, 2:4].astype('float32')
        z = samples[:, 4]
        top = float(np.quantile(z, .98))
        if np.quantile(z, .10) > .105 or top >= .18:
            continue
        bb = [x.min()-1, y.min()-1, x.max()+2, y.max()+2]
        box = tuple(np.rint(1000*np.array(bb)/[w,h,w,h]).astype(int).tolist())
        angle = math.radians(cv2.minAreaRect(xy)[2])
        c, s = math.cos(angle), math.sin(angle)
        ax = np.array([[c, -s], [s, c]])
        uv = xy @ ax
        lo, hi = np.quantile(uv, [.01, .99], axis=0)
        dim = tuple(sorted((hi-lo).tolist()))
        if dim[0] < .006 or dim[1] > .4:
            continue
        mid = (hi+lo)/2
        normalized = (uv-mid) / ((hi-lo)/2)
        rho = np.max(np.abs(normalized), axis=1)
        inside, outer = rho < .6, (rho > .8) & (z > top-.01)
        ring = False
        if inside.sum() >= 50 and outer.sum() >= 50:
            sectors = np.arctan2(*normalized[outer].T)
            occupied = np.count_nonzero(np.histogram(sectors, 12, (-np.pi,np.pi))[0] >= 2)
            ring = occupied >= 10 and top - np.quantile(z[inside], .3) >= .014
        # Top-only centring reduces viewpoint-induced sidewall bias on upright objects.
        cap = z > top-.005
        center = mid @ ax.T
        if not ring and cap.sum() >= 12:
            center = np.quantile(xy[cap], [.05, .95], axis=0).mean(0)
        fit,spread,top_width,body_width = 'extent',None,None,None
        if not ring:
            center,fit,spread,top_width,body_width = flat_top(xy,z,top,center)
        color = mode_color(rgb[y, x])
        out.append(Region(box, tuple(center.tolist()), top, dim, color,
                          len(samples), bool(ring), joined, fit, spread, top_width, body_width))
    return sorted(out, key=lambda r:r.xy)


def scope(obs):
    text = ' '.join(attr(obs, 'instruction').strip().lower().split())
    require(not re.search(r"\b(?:not|never|except|without|avoid|ignore|don't)\b", text),
            'unsupported instruction')
    if (re.search(r'\b(?:sort|classify|group|categorize|categorise)\b', text) and
            re.search(r'\b(?:baskets?|bins?|containers?|trays?|boxes|box)\b', text)):
        return 'sort', text
    if (re.search(r'\bcover\b', text) and re.search(r'\bblocks?\b', text)
            and re.search(r'\b(?:uncover|reveal|remove|lift)\b', text)):
        return 'cover', text
    raise Decline('unsupported instruction')


def sort_roles(obs, previous=()):
    """Return observations only. Previously seen receptacles are exclusion zones."""
    require(scope(obs)[0] == 'sort', 'requires sorting language')
    rs = regions(obs)
    goals = [r for r in rs if r.rim and r.dims[0] >= .08]
    exclusions = goals + list(previous)
    require(goals, 'no visible opening')
    sources = [r for r in rs if not r.rim and r.dims[0] < .14 and r.dims[1] < .22
               and all(separate(r.box,b.box) and
                       math.dist(r.xy,b.xy) > b.dims[1]/2+.01 for b in exclusions)]
    return sources, goals


def filter_menu(obs, menu, previous=()):
    """Only remove ambiguous pairs from a caller-supplied current-frame menu.

    The caller must still require a fresh semantic choice, route and contact checks.
    This function never fills in an action or modifies either endpoint.
    """
    require(all(float(attr(a,'opening')) >= .9 for a in attr(obs,'arms').values()),
            'arm occupied')
    src, dst = sort_roles(obs, previous)
    def unique(box, rs):
        return sum(1 for r in rs if r.box[0] <= (box[0]+box[2])/2 < r.box[2] and
                   r.box[1] <= (box[1]+box[3])/2 < r.box[3] and
                   all(a <= b for a,b in zip((r.box[0]-2,r.box[1]-2,box[2],box[3]),
                                              (box[0],box[1],r.box[2]+2,r.box[3]+2)))) == 1
    pairs = []
    for i,j in menu['valid']:
        require(1 <= i <= len(menu['items']) and 1 <= j <= len(menu['receptacles']),
                'invalid menu')
        x,y = menu['items'][i-1], menu['receptacles'][j-1]
        if separate(x,y) and unique(x,src) and unique(y,dst):
            pairs.append([i,j])
    return dict(menu, valid=pairs)


@dataclass(frozen=True)
class Pair:
    cup: Region
    block: Region


@dataclass(frozen=True)
class Memory:
    text: str
    pairs: tuple            # ordered by visible block image x
    uncover: tuple          # unique colours, in the order actually requested
    margin: float           # cost gap to next one-to-one assignment (metres)


def ordered_colors(text):
    tail = re.split(r'\b(?:uncover|reveal|lift|remove)\b', text)[-1]
    if 'order' in tail:
        tail = tail.split('order', 1)[-1]
    colors = re.findall(r'\b(?:red|blue|green|yellow|purple|orange)\b', tail)
    require(2 <= len(colors) <= 6 and len(set(colors)) == len(colors),
            'ambiguous colour sequence')
    return tuple(colors)


def cover_roles(obs):
    """Observe all cups and blocks before any occlusion. No guessed order."""
    mode, text = scope(obs)
    require(mode == 'cover', 'requires cover and uncover language')
    colors = ordered_colors(text)
    rs = regions(obs)
    blocks = []
    for color in colors:
        candidates = [r for r in rs if r.color == color and not r.rim and not r.joined
                      and r.dims[1] / r.dims[0] < 1.9]
        require(len(candidates) == 1, 'missing or ambiguous block ' + color)
        blocks.append(candidates[0])
    largest = max(r.dims[0] for r in blocks)
    highest = max(r.z for r in blocks)
    cups = [r for r in rs if r not in blocks and not r.rim and not r.joined
            and r.z >= 1.2*highest and r.dims[0] > 1.1*largest and
            r.dims[1] / r.dims[0] < 1.8 and r.dims[1] < .18]
    require(all(r.fit == 'rectangle' for r in blocks), 'uncertain square top')
    require(all(r.fit == 'circle' for r in cups), 'uncertain round top')
    require(len(cups) == len(blocks), 'incomplete or ambiguous cup set')
    require(all(separate(a.box,b.box) for i,a in enumerate(blocks+cups)
                for b in (blocks+cups)[i+1:]), 'overlapping roles')
    # Lateral and longitudinal distances are both measured on the table.
    # Relabeling the image or changing order tokens cannot move the coordinates.
    def cost(perm):
        return sum(math.dist(a.xy,b.xy) for a,b in zip(perm, blocks))
    scored = sorted(((cost(p),p) for p in permutations(cups)),key=lambda x:x[0])
    margin = scored[1][0] - scored[0][0]
    require(margin > .01, 'ambiguous cup assignment')
    pairs = sorted((Pair(c,b) for c,b in zip(scored[0][1],blocks)),
                   key=lambda p: p.block.box[0]+p.block.box[2])
    return Memory(text, tuple(pairs), colors, margin)


def reobserve(obs, memory):
    """Recover visible cups by geometric association after each release.

    A hidden colour is only an association with a recorded location. This
    observation cannot establish that the hidden block remained in place.
    """
    mode, text = scope(obs)
    require(mode == 'cover' and text == memory.text, 'instruction changed')
    rs = regions(obs)
    result = {}
    used = set()
    for pair in memory.pairs:
        cup, block = pair.cup, pair.block
        candidates = []
        for r in rs:
            if r.rim or r.joined or r.fit != cup.fit or r.color != cup.color or abs(r.z-cup.z) > .012:
                continue
            if max(abs(a-b) for a,b in zip(r.dims, cup.dims)) > .018:
                continue
            for tag, origin in [('initial',cup), ('over_block',block)]:
                if math.dist(r.xy, origin.xy) < .45*cup.dims[0]:
                    candidates.append((tag,r))
        require(len(candidates)==1 and candidates[0][1] not in used,
                'cup displaced, occluded or ambiguous')
        tag, r = candidates[0]
        used.add(r)
        visible = [b for b in rs if b.color == block.color and not b.rim
                   and abs(b.z-block.z) < .010 and math.dist(b.xy,block.xy)<.6*block.dims[0]]
        require((tag == 'initial' and len(visible) == 1) or (tag == 'over_block' and not visible),
                'cup/block evidence inconsistent')
        result[block.color] = dict(position=tag, cup=r, block=visible[0] if visible else None)
    return result
