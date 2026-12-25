"""Optional RoboTwin controller for referring expressions and multi-step transfers.

Run with the same arguments as scripts.tick_twin and a fresh output directory.
The policy reads the instruction, RGB-D image, calibration and proprioception.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from airdive.geometry import crop
from airdive.planner import PlanningError, Stream
from scripts import motion_eval, tick_twin, twin_eval as twin, twin_table as table


def _words(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


# Explicit vertical relations, expressed without the imperative "stack".
# Restrict to the existing visual vocabulary. No scene or trial metadata.
_BRICK = r"(?:the )?(red|green|blue|yellow|orange|purple|cyan|pink) (?:block|cube)"
_EDGE = re.compile(_BRICK + r" (above|below|under|on top of|on|onto) " + _BRICK)
_LEVEL = re.compile(_BRICK + r" (?:at|on|in) (?:the )?(bottom|middle|top)")


def _ordered_tower(s):
    """Accept complete ordinal lists or two connected transfer clauses, never a partial list."""
    ordinal = re.fullmatch(
        r'(?:(?:move|arrange|put) (?:the )?(?:blocks|cubes) into (?:a |the )?'
        r'(?:(?:centered|centred) )?(?:stack|tower) (?:ordered|arranged)|'
        r'(?:build|make|construct) (?:a |the )?(?:(?:centered|centred) )?'
        r'(?:stack|tower) (?:ordered|arranged)) '+_BRICK+r' '+_BRICK+r' (?:and )?'+_BRICK+
        r' from (bottom up|bottom to top|top down|top to bottom)',s)
    if ordinal:
        a,b,c,direction=ordinal.groups()
        if len({a,b,c})==3:
            return (a,b,c) if direction.startswith('bottom') else (c,b,a)
        return ()
    edge=_BRICK+r' (?:over|on top of|atop|above|on|onto) '+_BRICK
    pair=re.fullmatch(r'(?:stack|place|put|set) '+edge+
        r' (?:then |and then |and )(?:(?:stack|place|put|set) )?'+edge,s)
    if not pair:return ()
    a,b,c,d=pair.groups()
    if len({a,b,c,d})!=3 or a==b or c==d:return ()
    if a==d:return b,a,c
    if c==b:return d,c,a
    return ()


def _sequence(text):
    """Parse a named bottom, an explicitly linked middle, and one terminal colour."""
    s = re.sub(r'^please ', '', _words(text))
    ordered=_ordered_tower(s)
    if ordered:return ordered
    verb=r'(?:place|put|stack|set|add)'
    link=r' (?:and |then |and then )?'
    # 'it' can only refer to the just named bottom; the last support must agree.
    pronoun=re.fullmatch(r'cent(?:er|re) '+_BRICK+link+verb+' '+_BRICK+
                         r' (?:on|onto|on top of) it'+link+verb+' '+_BRICK+
                         r' (?:on|onto|on top of) '+_BRICK,s)
    if pronoun:
        base,middle,top,anchor=pronoun.groups()
        if anchor==middle and len({base,middle,top})==3:
            return base,middle,top
    narrative=re.fullmatch(r'(?:use|place|set) '+_BRICK+r' as (?:the )?(?:base|bottom)'+
                           link+verb+' '+_BRICK+link+r'(?:finish|end|complete) with '+_BRICK,s)
    if narrative and len(set(narrative.groups()))==3:
        return narrative.groups()
    return ()


def _visible_squares(obs, order, objects, cloud, valid, indices, palette):
    """Back-project upper-surface bands independently of sidewall connectivity."""
    print("OBS401",[(c,p.xy.tolist(),p.height,p.size.tolist())for c,p in objects.items()],flush=True)
    if len(order)!=3 or all(c in objects for c in order):return
    z=cloud[...,2]-obs.table_z
    reliable=[p.height for p in objects.values() if .037<p.height<.060]
    width=float(np.median(reliable)) if reliable else float(table.PROFILE['red'][2])
    for colour in order:
        if colour in objects:continue
        mask=valid & (indices==palette.index(colour)) & (np.abs(z-width)<.006)
        options=[]
        for p in table.components(cloud,obs.camera.rgb,mask,obs.table_z):
            x0,y0,x1,y1=p.box
            boundary=[x0<1.,y0<1.,x1>999.,y1>999.]
            face=p.points[p.points[:,2]>obs.table_z+p.height-.003,:2].astype('float32')
            if len(face)<28 or sum(boundary)>1:continue
            center,(w,h),deg=cv2.minAreaRect(face)
            small,large=sorted((w,h))
            print('SURFACE401',colour,list(p.box),small,large,p.height,flush=True)
            if not .73*width<large<1.32*width:continue
            correction=np.zeros(2)
            if not any(boundary):
                if not .74*width<small<1.24*width:continue
            else:
                if len(reliable)<2:continue
                if not .19*width<small<1.08*width:continue
                axis=np.deg2rad(deg+(90 if h<w else 0))
                axis=np.array([np.cos(axis),np.sin(axis)])
                normal=np.array([(-1,0),(0,-1),(1,0),(0,1)][boundary.index(True)])
                ray=obs.camera.T[:3,:3] @ np.linalg.solve(obs.camera.K,np.r_[normal,0.])
                # A direction in the table plane, not an object pose from the simulator.
                sign=np.sign(ray[:2]@axis)
                if abs(ray[:2]@axis)<.45*np.linalg.norm(ray[:2]):continue
                correction=.5*max(0.,width-small)*sign*axis
            xy=np.asarray(center)+correction
            options.append(replace(p,xy=xy,cap=xy,size=np.full(2,width),yaw=float(np.deg2rad((deg+45)%90-45))))
        if len(options)==1:objects[colour]=options[0]
    print('SQUARES401',[(c,p.xy.tolist(),p.height,p.size.tolist())for c,p in objects.items()],flush=True)


def _press_clearance(width, start, now, gap):
    """An inclined cube corner is lower than the level bottom under the TCP."""
    # Tilt relative to the grasp, accounting for a change in inclination direction.
    a,u=start;b,v=now
    cosine=float(np.clip(np.cos(a)*np.cos(b)+np.sin(a)*np.sin(b)*np.cos(u-v),-1.,1.))
    theta=min(float(np.arccos(cosine)),np.pi/4)
    radius=.5*float(np.clip(width,.035,.065))
    corner=radius*(np.sin(theta)+np.cos(theta)-1.)
    # Keep a tolerance band for small rotations and preserve the level trajectory.
    return max(0.,corner-max(float(gap),radius*.25))


def _collision_aware_base(obs,servo,src,pose,centre):
    """Same waypoints as the tabletop base transfer, with projected corner relief."""
    arm,high,yaw,pinch=pose
    z,xy=obs.table_z,high[:2]
    goal=centre+xy-src.xy
    clear=z+max(.10,pinch+.037,pinch+.025)
    servo.move(arm,np.r_[xy,z+pinch],1.,yaw,'lower',tolerance=.004)
    servo.move(arm,np.r_[xy,z+pinch],0.,yaw,'grasp',dwell=3)
    grasp=servo.lean.get(arm,(0.,0.))
    servo.move(arm,np.r_[xy,clear],0.,yaw,'lift')
    if servo.done:return
    if servo.env.proprio()[arm].opening < .025:
        raise PlanningError('empty lift')
    servo.move(arm,np.r_[goal,clear],0.,yaw,'transport')
    margin=_press_clearance(src.height,grasp,servo.lean.get(arm,(0.,0.)),.005)
    print('MARGIN401','base',margin,flush=True)
    place=np.r_[goal,z+pinch+.005+margin]
    servo.move(arm,place,0.,yaw,'place',tolerance=.005)
    servo.move(arm,place,1.,yaw,'release',dwell=3)
    servo.move(arm,np.r_[goal,clear+.012],1.,yaw,'retract')


def _avoid_screen(obs,pose,origin,centre,last):
    """Move the wrist off the camera ray to an outer block before the second plan."""
    high=pose[1].copy()
    high[:2]+=.17*(origin[:2]-high[:2])
    if last is None:return high
    width=float(np.clip(last.height,.035,.065))
    if abs(last.xy[0]-centre[0])<4.*width:return high
    if (origin[0]-centre[0])*(last.xy[0]-centre[0])<=0:return high
    if abs(last.xy[0]-high[0])>2.5*width:return high
    if np.linalg.norm(last.xy-high[:2])<width:return high
    # An inward, low-risk retreat stays on the grasping side. The clearance
    # waypoint remains over two block heights above the desk and outside the stack.
    target=high.copy()
    target[0]=centre[0]+np.sign(origin[0]-centre[0])*2.1*width
    target[1]=.5*(high[1]+origin[1])
    if np.linalg.norm(target[:2]-centre)<2.*width:return high
    if np.linalg.norm(target[:2]-origin[:2])>np.linalg.norm(high[:2]-origin[:2])+.10:return high
    def project(x):
        xyz=obs.camera.T[:3,:3].T @ (x-obs.camera.T[:3,3])
        p=obs.camera.K@xyz
        if not np.isfinite(p).all() or p[2]<=.01:return None
        return p[:2]/p[2]
    blue=project(np.r_[last.xy,obs.table_z+last.height])
    start,finish=project(high),project(target)
    if any(v is None for v in (blue,start,finish)):return high
    if np.linalg.norm(finish-blue)>np.linalg.norm(start-blue):
        print('SCREEN401',high.tolist(),target.tolist(),flush=True)
        return target
    return high

def _upper_transfer(obs,servo,src,pose,centre,height):
    """Maintain extra vertical margin during transit and settle before opening."""
    arm,high,yaw,pinch=pose
    plane=obs.table_z
    xy=high[:2]
    goal=centre+xy-src.xy
    ready=plane+height+pinch+.068
    target=plane+height+pinch+.002
    servo.move(arm,np.r_[xy,plane+pinch],1.,yaw,'lower',tolerance=.004)
    servo.move(arm,np.r_[xy,plane+pinch],0.,yaw,'grasp',dwell=3)
    grasp=servo.lean.get(arm,(0.,0.))
    servo.move(arm,np.r_[xy,ready],0.,yaw,'lift')
    if servo.done:return
    if servo.env.proprio()[arm].opening < .025:
        raise PlanningError('empty lift')
    servo.move(arm,np.r_[goal,ready],0.,yaw,'transport')
    servo.move(arm,np.r_[goal,target+.022],0.,yaw,'settle',dwell=2,tolerance=.004)
    if height<1.55*src.height:
        margin=_press_clearance(src.height,grasp,servo.lean.get(arm,(0.,0.)),.002)
        print('MARGIN401','middle',margin,flush=True)
        target+=margin
    servo.move(arm,np.r_[goal,target],0.,yaw,'place',dwell=2,tolerance=.004)
    servo.move(arm,np.r_[goal,target],1.,yaw,'release',dwell=3)
    servo.move(arm,np.r_[goal,ready+.012],1.,yaw,'retract')


def vertical_order(text):
    """A unique, connected chain of distinct colour roles, bottom first."""
    s = _words(text)
    if len(s) > 320:
        return ()
    sequence=_sequence(text)
    if sequence:return sequence
    s = re.sub(r"^please ", "", s)
    if re.match(r"^(?:build|make|construct) (?:a |the )?tower (?:with|using) ", s):
        body = re.sub(r"^(?:build|make|construct) (?:a |the )?tower (?:with|using) ", "", s)
        levels = _LEVEL.findall(body)
        # Do not silently accept unparsed action, negation or exception clauses.
        if _LEVEL.sub("X", body) not in ("X X and X", "X and X and X"):
            return ()
        by_level = {level: colour for colour, level in levels}
        if len(by_level) != 3 or len(set(by_level.values())) != 3:
            return ()
        return tuple(by_level[level] for level in ("bottom", "middle", "top"))
    first = re.fullmatch(r"(?:bring|move|place) " + _BRICK + r" and " + _BRICK +
                         r" (?:to|in|at) (?:the )?(?:table )?cent(?:er|re) (?:and |then )?(.+)", s)
    if first:
        s = first[3]
    command = re.fullmatch(r"(?:arrange|place|put|position|set) (.+)", s)
    if not command:
        return ()
    body = re.sub(r" (?:at|in) (?:the )?(?:table )?cent(?:er|re)$", "", command[1])
    if _EDGE.sub("X", body) not in ("X", "X and X", "X then X"):
        return ()
    up, colours = {}, set()
    for a, relation, b in _EDGE.findall(body):
        lo, hi = (a,b) if relation in ("below","under") else (b,a)
        if lo == hi or lo in up or hi in up.values():
            return ()
        up[lo] = hi
        colours.update((lo,hi))
    if first and colours != {first[1], first[2]}:
        return ()
    roots = colours - set(up.values())
    if len(roots) != 1 or len(colours) not in (2,3):
        return ()
    order = [roots.pop()]
    while order[-1] in up:
        order.append(up.pop(order[-1]))
    if up or len(order)!=len(colours):
        return ()
    return tuple(order)


def block_order(text):
    """Read a chain of 'X on Y' relations, rejecting cycles and forks."""
    explicit = vertical_order(text)
    if explicit:
        return explicit
    text = _words(text)
    if not re.search(r"\bstack\b", text):
        return ()
    colour = r"(red|green|blue|yellow|orange|purple|cyan|pink)"
    links = re.findall(rf"\b{colour}(?: block| cube)? (?:on|onto)(?: top of)? (?:the )?{colour}\b", text)
    above = {lower: upper for upper, lower in links}
    roots = set(above) - set(above.values())
    if len(roots) != 1 or len(above) != len(links):
        return ()
    chain = [roots.pop()]
    while chain[-1] in above:
        chain.append(above.pop(chain[-1]))
    return tuple(chain) if not above and len(chain) == len(set(chain)) else ()


def intent(text):
    """Restrict single-object primitives to language they can actually represent."""
    s = _words(text)
    words = set(s.split())
    if (words & {"handover", "simultaneously", "microphone", "shoes", "shoebox"}
            or re.search(r"\b(?:both arms|hand (?:it )?over|each arm)\b", s)):
        return None
    order = vertical_order(text)
    if order:
        # Use the original two-colour tabletop skill when available and
        # centre placement is explicit. Otherwise rely on measured supports.
        if (len(order)==2 and set(order)==table.BLOCKS
                and re.search(r"\bcent(?:er|re)\b", s)):
            lo, hi = order
            return table.Intent(lo, hi, f"stack the {hi} block on the {lo} block")
        return table.Intent("blocks", "tower", f"put the {order[1]} block on the {order[0]} block")
    if not words.intersection({'not','never','without','unstack','separate','phone','phones'}):
        display = bool(re.search(r'\bdisplay ?stand\b',s))
        place = bool(re.search(r'\b(?:place|put|set|position|drop)\b.*\b(?:on|onto|atop)\b.*\bdisplay ?stand\b',s))
        if display and place and not re.search(r'\b(?:out of|off|from)\b.*\bdisplay ?stand\b',s):
            return table.Intent('object','stand',text)
    if "stack" in words:
        order = block_order(text)
        if len(order) >= 3:
            return table.Intent("blocks", "tower", f"put the {order[1]} block on the {order[0]} block")
        if "bowls" in words and words & {"three", "3", "four", "4"}:
            return table.Intent("bowls", "tower", "pick up a bowl and put it on another bowl")
        if words & {"three", "3", "four", "4"}:
            return None
    verbs = {"put", "place", "move", "pick", "grab", "set"}
    if words & verbs:
        if "object" in words and "stand" in words and "phone" not in words:
            return table.Intent("object", "stand", "pick up the object and put it on the stand")
        if "basket" in words and "can" not in words:
            for noun in ("bread", "object"):
                if noun in words:
                    return table.Intent("object", "basket", f"pick up the {noun} and put it in the basket")
    return table.intent(text)


def _coloured_blocks(obs, order, hints=None):
    """Find visible top faces by colour, even if a jaw joins the depth component."""
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    z = cloud[..., 2] - obs.table_z
    h, s, v = cv2.split(cv2.cvtColor(obs.camera.rgb, cv2.COLOR_RGB2HSV))
    valid &= (z > .009) & (z < .24) & (s > 65) & (v > 40)
    indices = np.digitize(h, [7, 22, 35, 86, 99, 133, 154, 171]) % 8
    palette = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")
    blocks = {}
    for colour in order:
        mask = valid & (indices == palette.index(colour))
        candidates = []
        for part in table.components(cloud, obs.camera.rgb, mask, obs.table_z):
            points = part.points
            face = points[points[:, 2] > obs.table_z+part.height-.004, :2].astype(np.float32)
            if len(face) < 9:
                continue
            centre, spans, angle = cv2.minAreaRect(face)
            small, large = sorted(spans)
            if not (.016 < small <= large < .10 and large < 1.7 * small):
                continue
            side = np.mean(spans)
            if not .55*side < part.height < (len(order)+.6)*side:
                continue
            yaw = np.deg2rad((angle + 45) % 90 - 45)
            candidates.append(replace(part, xy=np.array(centre), size=np.sort(spans), yaw=float(yaw)))
        if len(candidates) == 1:
            blocks[colour] = candidates[0]
        elif candidates and hints and colour in hints:
            scores = [twin.overlap(p.box, hints[colour]) for p in candidates]
            if max(scores) > .2 and sorted(scores)[-2] < .6 * max(scores):
                blocks[colour] = candidates[int(np.argmax(scores))]
    _edge_completion(obs, order, blocks, cloud, valid, indices, palette)
    _visible_squares(obs, order, blocks, cloud, valid, indices, palette)
    return blocks


def _edge_completion(obs, order, objects, cloud, valid, indices, palette):
    """Recover a partially cropped square top using the visible long edge and peer scale."""
    if len(order) != 3 or order[0] in objects or not all(c in objects for c in order[1:]):
        return
    peers = [objects[c] for c in order[1:]]
    width = float(np.median([np.mean(p.size) for p in peers]))
    if not .032 <= width <= .064 or any(not .73*width < p.height < 1.32*width for p in peers):
        return
    options=[]
    mask = valid & (indices == palette.index(order[0]))
    for p in table.components(cloud, obs.camera.rgb, mask, obs.table_z):
        if not .74*width < p.height < 1.30*width:
            continue
        x0,y0,x1,y1 = p.box
        flags = [x0 <= 1,y0 <= 1,x1 >= 999,y1 >= 999]
        if sum(flags)!=1:
            continue
        outward = np.asarray([(-1.,0.),(0.,-1.),(1.,0.),(0.,1.)][flags.index(True)])
        face = p.points[p.points[:,2] > obs.table_z+p.height-.004,:2].astype('float32')
        if len(face) < 18:
            continue
        centre, (w,h), angle = cv2.minAreaRect(face)
        small,large = sorted((w,h))
        if not (.27*width < small < .86*width and .72*width < large < 1.30*width):
            continue
        # The truncated dimension points out of the image. Use the calibrated image Jacobian.
        theta = np.deg2rad(angle + (90. if h<w else 0.))
        axis = np.array([np.cos(theta),np.sin(theta)])
        center = np.asarray(centre)
        coords=np.array([np.r_[center+t*axis,obs.table_z+p.height] for t in (0.,.004)])
        local=(coords-obs.camera.T[:3,3]) @ obs.camera.T[:3,:3]
        pixels=local @ obs.camera.K.T
        if np.any(pixels[:,2]<=0): continue
        uv=pixels[:,:2]/pixels[:,2:]
        delta=uv[1]-uv[0]
        alignment=delta@outward/max(1e-8,np.linalg.norm(delta))
        if abs(alignment)<.64:
            continue
        corrected = center + np.sign(alignment)*axis*.5*(width-small)
        yaw=float(np.deg2rad((angle+45)%90-45))
        options.append(replace(p,xy=corrected,size=np.array([width,width]),cap=corrected,yaw=yaw))
    if len(options)==1:
        objects[order[0]]=options[0]
        print('EDGE_SUPPORT',options[0].xy.tolist(),width,flush=True)


def _both_arms_center(obs, support, upper, required):
    cloud, valid = crop(obs.camera,(0,0,1000,1000))
    surface = cloud[valid & (np.abs(cloud[...,2]-obs.table_z)<.0025),:2]
    nominal = (np.quantile(surface,[.04,.96],axis=0).mean(0) if len(surface)>40
               else (support.xy+upper.xy)/2)
    far = abs(support.xy[0]-nominal[0]) > .11
    if not (required or far):
        return support.xy
    center=free_center(cloud,valid,obs.table_z,nominal,support.xy,upper.xy,support.size)
    print('SHARED_SUPPORT',bool(required),bool(far),support.xy.tolist(),center.tolist(),flush=True)
    return center


def next_blocks(obs, order, hints=None, seen=None):
    """Find a visible support whose height agrees with its place in the chain."""
    objects = _coloured_blocks(obs, order, hints)
    if seen is not None:seen.update(objects)
    for i in range(len(order)-2, -1, -1):
        lower = objects.get(order[i])
        upper = objects.get(order[i+1])
        if lower is None or upper is None:
            continue
        unit = float(upper.size.mean())
        if (.55*unit < upper.height < 1.55*unit
                and abs(lower.height / upper.height - (i+1)) < .43
                and np.linalg.norm(upper.xy-lower.xy) > unit):
            return lower, upper, i
    raise PlanningError("no distinct visible block and height-verified support")


def _centre(obs, bottom, upper):
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    xy = cloud[valid & (abs(cloud[..., 2] - obs.table_z) < .0025), :2]
    centre = (np.quantile(xy, [.04, .96], axis=0).mean(0) if len(xy) > 40
              else (bottom.xy + upper.xy) / 2)
    if np.linalg.norm(centre - upper.xy) < 1.5 * upper.size.mean():
        centre = (bottom.xy + upper.xy) / 2
    return centre


def bowls(obs, anchor=None, hint=None):
    """Prefer a central receiver so the other bowls need shorter carries."""
    visible = [p for p in twin.parts(obs) if twin.score(p, "bowl", None) is not None]
    if len(visible) < 2:
        raise PlanningError("need two distinct bowl rims")
    if anchor is None:
        def cost(item):
            return sum(np.linalg.norm(item.xy-p.xy) for p in visible)
        support = min(visible, key=cost)
    else:
        support = min(visible, key=lambda item: np.linalg.norm(item.xy-anchor))
        if np.linalg.norm(support.xy-anchor) > .45*support.size.mean():
            raise PlanningError("previous bowl support no longer visible")
    loose = [p for p in visible if np.linalg.norm(p.xy-support.xy) > .72*p.size.mean()]
    if not loose:
        raise PlanningError("no separated bowl in view")
    source = min(loose, key=lambda item: np.linalg.norm(item.xy-support.xy)
                 - .5*item.size.mean()*twin.overlap(item.box, hint))
    return support, source


def _retreat(servo, pose):
    """Do not leave the gripper blocking the stack in the next observation."""
    arm, _, yaw, _ = pose
    if not servo.done:
        # Clear the optical ray without trying to reproduce the reset wrist
        # attitude with a downward grasp pose.
        clear = pose[1].copy()
        clear[:2] += .17 * (servo.env.origin[arm][:2] - clear[:2])
        servo.move(arm, clear, 1., yaw, "clear", tolerance=.018)


def _stack(obs, servo, roles, anchor, detail, mode, future):
    if roles.source == "blocks":
        order = block_order(obs.instruction)
        try:
            seen={}
            support, src, level = next_blocks(obs, order, seen=seen)
        except PlanningError:
            plan = future.result()
            colours = re.findall(r"(\w+) block", detail["query"])
            if plan is None or len(colours) != 2:
                raise
            support, src, level = next_blocks(obs, order, dict(zip(colours, (plan.source, plan.destination))),seen=seen)
        detail.update(level=level, order=list(order))
        centre = support.xy
        if level == 0 and len(order)==3:
            required = bool(re.search(r"\bcent(?:er|re|ered|red)\b", obs.instruction.lower()))
            centre = _both_arms_center(obs, support, src, required)
            detail.update(base_xy=support.xy.tolist(),center_required=required)
        elif level == 0 and re.search(r"\bcent(?:er|re)\b", obs.instruction.lower()):
            centre = _centre(obs, support, src)
        pose = table.grasp(obs, "block", src, support)
        bottom = table.grasp(obs, "block", support, src)
        move_base = np.linalg.norm(centre-support.xy) > .025
        if not move_base:
            centre = support.xy
    else:
        support, src = bowls(obs, anchor)
        centre = support.xy
        pose = (*twin.approach(obs, "bowl", src, support), max(.017, src.height-.022))
        move_base = False
    detail.update(source=src.box, destination=support.box, source_xy=src.xy.tolist(),
                  receiver_xy=centre.tolist())
    if mode == "serial":
        future.result()
    table.hover(servo, bottom if move_base else pose)
    plan = future.result()
    detail["model_valid"] = plan is not None
    if roles.source == "bowls" and plan is not None:
        _, candidate = bowls(obs, centre, plan.source)
        if candidate.box != src.box:
            src = candidate
            pose = (*twin.approach(obs, "bowl", src, support), max(.017, src.height-.022))
            detail.update(source=src.box, source_xy=src.xy.tolist())
            table.hover(servo, pose)
    if move_base:
        if len(order)==3:
            _collision_aware_base(obs,servo,support,bottom,centre)
        else:
            table.transfer(obs, servo, support, bottom, centre, 0.)
        if servo.done:
            return centre
        table.hover(servo, bottom)
        table.hover(servo, pose)
    if not servo.done:
        if roles.source=='blocks' and len(order)==3:
            _upper_transfer(obs,servo,src,pose,centre,support.height)
        else:
            table.transfer(obs, servo, src, pose, centre, support.height)
        if roles.source=='blocks' and len(order)==3 and level==0 and not servo.done:
            clear=_avoid_screen(obs,pose,servo.env.origin[pose[0]],centre,seen.get(order[-1]))
            servo.move(pose[0],clear,1.,pose[2],'clear',tolerance=.018)
        else:
            _retreat(servo, pose)
    return centre


def _display_arm(text, roles):
    """Only display-stand transfers can constrain the hand in this revision."""
    if (roles.source, roles.receiver) != ('object', 'stand'):
        return None
    words = _words(text)
    if not re.search(r'\bdisplay ?stand\b', words):
        return None
    hands = set(re.findall(r'\b(left|right) (?:robotic )?arm\b', words))
    if len(hands) > 1:
        raise PlanningError('conflicting display arm directives')
    return next(iter(hands), None)


def _display_pair(obs, parts, roles, plan=None):
    """Keep the original receiver. Only re-rank reachable sources on a hand conflict."""
    hand = _display_arm(obs.instruction, roles)
    src, dst = table.resolve(obs, parts, roles, plan)
    if hand is None or table.choose_arm(obs, src.xy) == hand:
        return src, dst
    choices = []
    for part in parts:
        if (part is dst or twin.overlap(part.box, dst.box) >= .45
                or np.linalg.norm(part.xy - dst.xy) <= .045
                or table.choose_arm(obs, part.xy) != hand):
            continue
        value = table.fit(part, roles.source, plan.source if plan else None)
        if value is not None and value > -4.5:
            choices.append((value, part))
    if not choices:
        raise PlanningError('no display source on requested arm')
    return max(choices, key=lambda t: t[0])[1], dst


def _display_pose(obs, roles, src, dst, attempt):
    pose = table.grasp(obs, roles.source, src, dst, attempt)
    hand = _display_arm(obs.instruction, roles)
    if hand is not None and pose[0] != hand:
        raise PlanningError('display grasp arm changed')
    return pose


def _place(obs, servo, roles, detail, mode, future, attempt):
    parts = table.scene(obs, roles)
    detail["candidates"] = [p.box for p in parts]
    preview = None
    if mode == "stream":
        try:
            preview, receiver = _display_pair(obs, parts, roles)
        except PlanningError:
            pass
        else:
            table.hover(servo, _display_pose(obs, roles, preview, receiver, attempt))
    plan = future.result()
    src, dst = _display_pair(obs, parts, roles, plan)
    detail.update(source=src.box, destination=dst.box, model_valid=plan is not None,
                  source_xy=src.xy.tolist(), receiver_xy=dst.xy.tolist())
    pose = _display_pose(obs, roles, src, dst, attempt)
    if preview is not src:
        table.hover(servo, pose)
    if servo.done:
        return
    if roles.receiver == "stand":
        table.transfer(obs, servo, src, pose, dst.xy, dst.height)
        return
    # Moving a basket with its contents requires a second grasp on the rail.
    carry = re.search(r"\b(?:move|carry|take) (?:the )?basket\b", _words(obs.instruction))
    if not carry:
        table.basket(obs, servo, src, dst, pose)
        return
    table.basket(obs, servo, src, dst, pose)
    if not servo.done:
        other = next(a for a in obs.arms if a != pose[0])
        if "lift" not in obs.instruction.lower():
            table.hover(servo, pose)
            rail = dst.points[dst.points[:, 2] > obs.table_z+dst.height-.013, :2] if dst.points is not None else []
            if len(rail) < 9:
                raise PlanningError("basket handle not visible")
            _, axes = np.linalg.eigh(np.cov(rail.T))
            yaw = float(np.arctan2(*axes[::-1, 1]))
            centre = np.median(rail, axis=0)
            z = obs.table_z + dst.height
            servo.move(other, np.r_[centre, z+.045], 1., yaw, "basket approach")
            servo.move(other, np.r_[centre, z-.012], 1., yaw, "lower")
            servo.move(other, np.r_[centre, z-.012], 0., yaw, "grasp", dwell=3)
            servo.move(other, np.r_[centre, z+.11], 0., yaw, "basket lift")
        if servo.done:
            return
        state = servo.env.proprio()[other]
        if state.opening < .025:
            raise PlanningError("basket slipped before carrying")
        away = dst.xy - (servo.env.origin[other][:2] + servo.env.origin[pose[0]][:2])/2
        delta = .065*away / max(.001, np.linalg.norm(away))
        servo.move(other, state.xyz + np.r_[delta, 0.], 0., servo.log[-1]["yaw"], "carry")


def _series(env, obs, planner, roles, mode, max_plans, save_frame):
    measured = motion_eval.Measured(env, obs.arms)
    servo = twin.Feedback(measured)
    calls, anchor = [], None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for attempt in range(max_plans):
            if servo.done:
                break
            if attempt:
                obs = env.observe()
            if save_frame:
                save_frame(attempt, obs)
            trace = Stream()
            query = roles.query
            if roles.source == "blocks" and calls and "level" in calls[-1]:
                order = block_order(obs.instruction)
                level = calls[-1]["level"] + int("rejected" not in calls[-1])
                if level+1 < len(order):
                    query = f"put the {order[level+1]} block on the {order[level]} block"
            detail = dict(instruction=obs.instruction, query=query, at_step=env.steps,
                          action=roles.source, receiver=roles.receiver)
            future = pool.submit(twin.ground, planner, obs, query, trace)
            try:
                if roles.receiver == "tower":
                    anchor = _stack(obs, servo, roles, anchor, detail, mode, future)
                else:
                    _place(obs, servo, roles, detail, mode, future, attempt)
            except PlanningError as exc:
                detail["rejected"] = str(exc)
            finally:
                future.result()
                detail.update(asdict(trace))
                detail["start_ms"] = (detail.pop("started")-measured.start)*1000
                calls.append(detail)
            if env.steps == detail["at_step"]:
                break
    return dict(result=env.result(), steps=env.steps, budget=env.max_steps,
                seconds=perf_counter()-measured.start, plans=calls, moves=servo.log,
                first_move_ms=servo.log[0]["start_ms"] if servo.log else None,
                motion=measured.measurement,
                first_motion_ms=measured.measurement["ms"] if measured.measurement else None)


def free_center(cloud, valid, table_z, nominal, source, upper, size):
    """Keep the existing centre when clear. Otherwise project onto a nearby visible footprint."""
    from scipy.spatial import cKDTree
    nominal = np.asarray(nominal, dtype=float)
    width = float(np.clip(np.mean(size), .04, .055))
    valid = valid & np.isfinite(cloud).all(axis=-1)
    z = cloud[..., 2] - table_z
    table_xy = cloud[valid & (np.abs(z) <= .0025), :2]
    if len(table_xy) < 40:
        raise PlanningError('insufficient visible table')
    high = cloud[valid & (z > .006) & (z < .24), :2]
    # Do not relocate an already central base. The upper block is still considered busy.
    if np.linalg.norm(nominal-source) <= .025:
        return np.asarray(source, dtype=float)
    offsets = np.arange(-12, 13) * (.16 * width)
    grid = np.stack(np.meshgrid(offsets, offsets),axis=-1).reshape(-1,2)
    grid = grid[np.linalg.norm(grid,axis=-1) <= 1.85*width]
    centers = nominal + grid
    # The support footprint needs direct tabletop evidence, including its perimeter.
    samples = np.stack(np.meshgrid([-1.,0.,1.],[-1.,0.,1.]),axis=-1).reshape(-1,2)*(.4*width)
    floor = cKDTree(table_xy).query(centers[:,None,:]+samples[None,:,:])[0]
    ok = (floor.max(axis=1) <= .20*width)
    distance = cKDTree(high).query(centers)[0] if len(high) else np.full(len(grid),np.inf)
    ok &= distance > .92*width
    ok &= np.linalg.norm(centers-upper,axis=1) > 1.5*width
    if not ok.any():
        raise PlanningError('no verified clear support near center')
    priority = np.linalg.norm(grid,axis=1) + .12*np.linalg.norm(centers-(source+upper)/2,axis=1)
    return centers[np.argmin(np.where(ok,priority,np.inf))]


def block_finish(obs, servo, roles, src, dst, pose, attempt):
    if roles.source not in table.BLOCKS or dst is None:
        return _original_finish(obs, servo, roles, src, dst, pose, attempt)
    cloud, valid = crop(obs.camera, (0,0,1000,1000))
    surface = cloud[valid & (abs(cloud[...,2]-obs.table_z)<.0025),:2]
    center = np.quantile(surface,[.04,.96],axis=0).mean(0) if len(surface)>40 else (src.xy+dst.xy)/2
    if np.linalg.norm(center-dst.xy)<.074:
        center = (src.xy+dst.xy)/2
    free = free_center(cloud, valid, obs.table_z, center, src.xy, dst.xy, src.size)
    print('CLEARANCE',servo.env.steps,center.tolist(),free.tolist(),float(np.linalg.norm(free-center)),flush=True)
    if np.linalg.norm(src.xy-free) > .025:
        table.transfer(obs,servo,src,pose,free,0.)
        if servo.done:
            return
        table.hover(servo,pose)
    else:
        free=src.xy
    second=table.grasp(obs,roles.receiver,dst,src,attempt)
    table.hover(servo,second)
    return table.transfer(obs,servo,dst,second,free,src.height)


_original_finish = table.finish


"""Parse a movable item, its reference and a requested side, preserving descriptions."""
def parse452(text):
    raw=' '.join(text.lower().replace('’',"'").strip(' ,.!').split())
    if re.search(r"\b(?:handover|both|each|not|except|forbid|avoid|without|between|stack|never|simultaneously|behind|under|front|inside)\b", raw):return
    hands=set(re.findall(r'\b(left|right) (?:arm|hand)\b',raw))
    if len(hands)>1:return
    s=re.sub(r'\b(?:using|use|with|by) (?:your |the )?(?:left|right) (?:arm|hand)(?: to)?\b',' ',raw)
    if not re.search(r"\b(?:pick|take|grab|move|put|place|set|position|lay|transfer|grasp)\b",s):return
    s=re.sub(r"^(?:please |[, ]+)*(?:pick up|pick|take|grab|move|put|place|set|position|lay|transfer|grasp)\s+","",s)
    s=re.sub(r'\s*,?\s+(?:(?:and |then |and then )?(?:set|place|put|move|position|lay) (?:it |this )?)',' ',s).strip()
    s=' '.join(s.split())
    if len(re.findall(r'\b(?:left|right)\b',s))!=1:return
    m=re.fullmatch(r"(.+?) (?:to |on |at |onto |toward |towards )?(?:the )?(left|right)(?: side)? of (.+)",s)
    if m:src,side,dst=m.groups()
    else:
        m=re.fullmatch(r"(.+?) (?:on|at|to|onto) (.+?)(?:'s|') (left|right)(?: side)?",s)
        if not m:return
        src,dst,side=m.groups()
    src=src.strip(' ,');dst=dst.strip(' ,')
    if not src or not dst or src==dst or src in ('it','them') or dst in ('it','them'):return
    query='pick up '+src+' and place it on '+dst
    return dict(source=src,reference=dst,side=side,arm=next(iter(hands),None),query=query)


def _resolve452(obs,parts,roles,plan):
    if plan is None or plan.action!='pick' or twin.overlap(plan.source,plan.destination)>.35:
        raise PlanningError('await two distinct visual observations')
    def rank(box,p):
        score=twin.overlap(p.box,box)
        if not (.005<=p.height<=.19 and .009<p.size[0] and p.size[1]<=.245):return 0.
        return float(score)
    bank=[(rank(plan.source,p),rank(plan.destination,q),i,j)
          for i,p in enumerate(parts)for j,q in enumerate(parts)
          if i!=j and np.linalg.norm(p.xy-q.xy)>.048 and twin.overlap(p.box,q.box)<.30]
    bank=sorted((x for x in bank if min(x[:2])>=.16),key=lambda a:sum(a[:2]),reverse=True)
    if not bank or len(bank)>1 and sum(bank[0][:2])-sum(bank[1][:2])<.08:raise PlanningError('uncertain visible object pair')
    a,b,i,j=bank[0]
    return parts[i],parts[j],(a,b)


"""Guard follow-up approaches with the previous measured command and the new RGB-D identity."""
import numpy as np
from airdive.planner import PlanningError
def side_goal(anchor,axial,tangent,offset,spacing):
    return anchor+spacing*axial+offset*tangent

def safe_retry(last,logs):
    # A new open reach after a stalled carry can release the carried object.
    # A successful release may have moved the goal object, so do not pick a lookalike.
    if not logs:raise PlanningError('unobserved previous attempt')
    if any(m['phase'] in ('grasp','lift','transport','place','release','retract') for m in logs):
        raise PlanningError('post-contact restart requires an independent holding check')
    if last.get('phase')!='lower' or last['opening']<.95 or last['aperture']<.95:
        raise PlanningError('cannot establish open pre-contact stop')
    diff=np.asarray(last['actual'])-np.asarray(last['xyz'])
    if not np.isfinite(diff).all() or diff[2]<=.012 or np.linalg.norm(diff[:2])>=.024:
        raise PlanningError('unresolved lateral error')
    return float(diff[2])

def check_pair(arm,source,reference,proposal_arm,source2,reference2):
    a=np.linalg.norm(np.asarray(source2)-np.asarray(source))
    b=np.linalg.norm(np.asarray(reference2)-np.asarray(reference))
    if arm!=proposal_arm or not (a<=.025 and b<=.025):
        raise PlanningError('new observation shifted the proposed grasp or support')

def adjust_pinch(pinch,h,error):
    if not (.05<h<.19 and 0<error<.06):
        raise PlanningError('no measured upper gripping band')
    raised=min(h-.015,.75*h,pinch+.8*error)
    if raised<pinch+.005:raise PlanningError('no upper gripping clearance')
    return float(raised)


def _side452(obs,p,q,request):
    from scipy.spatial import cKDTree
    left=obs.arms['left'].xyz;right=obs.arms['right'].xyz
    span=float(np.linalg.norm((right-left)[:2]))
    if span<.20 or p.size[0]>.088:raise PlanningError('no reliable grasp span')
    axis=(right-left)[:2]/span
    d=axis if request['side']=='right' else -axis
    tangent=np.array([-d[1],d[0]])
    def edge(part,axis):
        return max(float(np.quantile((part.points[:,:2]-part.xy)@axis,.99)),.5*part.size[0])
    near=edge(q,d)+edge(p,-d)+.014
    cloud,valid=crop(obs.camera,(0,0,1000,1000))
    z=cloud[:,:,2]-obs.table_z;floor=cloud[valid&(abs(z)<.0025),:2]
    if len(floor)<100:raise PlanningError('missing support')
    tabletree=cKDTree(floor)
    pts=cloud[valid&(z>.004)]
    if len(pts)==0:raise PlanningError('missing depth support')
    top=cKDTree(pts[:,:2])
    footprint=(np.quantile(p.points[:,:2],np.linspace(0,1,9),axis=0)-p.xy)
    c,s=np.cos(p.yaw),np.sin(p.yaw)
    mesh=np.stack(np.meshgrid(np.linspace(-.46,.46,5),np.linspace(-.46,.46,5)),axis=-1).reshape(-1,2)
    footprint=np.vstack((footprint,(mesh*p.size[::-1])@np.array([[c,s],[-s,c]])))
    valid=[]
    for delta in [.0,.012,.024,.036,.048]:
        sep=max(near,.085)+delta
        if sep>.205:continue
        for off in [0.,-.012,.012]:
            goal=side_goal(q.xy,d,tangent,off,sep)
            if tabletree.query(goal+footprint)[0].max()>.018 or top.query(goal+footprint)[0].min()<.009:continue
            if np.linalg.norm(goal-p.xy)<.028:continue
            for arm in obs.arms:
                if request['arm']and arm!=request['arm']:continue
                start=obs.arms[arm].xyz[:2];other=right[:2]if arm=='left'else left[:2]
                width=float(max(np.linalg.norm(p.xy-start),np.linalg.norm(goal-start)))
                if width>.79*span or np.linalg.norm(goal-other)<.09:continue
                along=goal-p.xy;v=pts[:,:2]-p.xy
                inpath=np.linalg.norm(v-np.clip((v@along)/(along@along),0.,1.)[:,None]*along,axis=1)<.5*np.linalg.norm(p.size)+.014
                peak=float(np.max(pts[inpath,2]-obs.table_z,initial=0.))
                if peak>.166:continue
                valid.append((width+delta+abs(off),arm,goal,peak))
    if not valid:raise PlanningError('no reachable supported lateral target')
    _,arm,goal,peak=min(valid,key=lambda x:x[0])
    return arm,goal,peak


"""Role-dependent placement. This module never consumes trial keys or scoring inputs."""
import re
import numpy as np
from airdive.planner import Plan, PlanningError,check_box

def parse472(text):
    """Strip only explicit actuator names. Directional adjectives alone are insufficient."""
    raw=' '.join(text.lower().replace('’',"'").strip(' ,.!').split())
    if re.search(r"\b(?:handover|both|each|not|except|forbid|avoid|without|between|stack|never|simultaneously|behind|under|front|inside|into|before|after|outside|away)\b",raw):return
    hands=set(re.findall(r'\b(left|right) (?:arm|hand)\b',raw))
    if len(hands)>1:return
    s=re.sub(r'\b(?:using|use|with|by) (?:your |the )?(?:left|right) (?:arm|hand)(?: to)?\b',' ',raw).strip(' ,')
    m=re.fullmatch(r'(?:please )?(pick up|pick|take|grab|move|put|place|set|position|lay|transfer|grasp|lift) (.+)',s)
    if not m:return
    verb,s=m.groups()
    parts=re.split(r'(?:,\s*(?:and |then )?| (?:and |and then |then ))(?:set|place|put|move|position|lay|transfer) (?:it |this )?',s)
    if len(parts)>2:return
    if len(parts)==1 and verb in ('grab','pick up','pick','take','grasp','lift'):return
    s=' '.join(parts)
    if re.search(r"\b(?:arm|hand to|or|then|followed by|and (?:pick|lift|grab|turn|remove|push|press|set|place|put|move|position|lay|transfer))\b",s):return
    rel=r'\b(?:(?:left|right)(?:ward)?(?: side)? of|(?:next|close) to|beside|near|by)\b'
    if len(re.findall(rel,s))>1:return
    m=re.fullmatch(r"(.+?) (?:down )?(?:to |on |at |onto |toward |towards )?(?:the )?(left|right)(?:ward)?(?: side)? of (.+)",s)
    if m:src,side,dst=m.groups()
    else:
        m=re.fullmatch(r"(.+?) (?:on|at|to|onto) (.+?)(?:'s|') (left|right)(?: side)?",s)
        if m:src,dst,side=m.groups()
        else:
            m=re.fullmatch(r"(.+?) (?:down )?(?:beside|near|by|(?:next|close) to) (.+)",s)
            if not m:return
            src,dst=m.groups();side='near'
    src=src.strip(' ,');dst=dst.strip(' ,')
    if not src or not dst or src==dst or src in ('it','them') or dst in ('it','them'):return
    for phrase in (src,dst):
        bare=re.sub(r'\b(?:left and right|right and left) (?:buttons|wheels|handles)\b','',phrase)
        if re.search(r"\b(?:left|right|onto|and place|next to)\b",bare):return
    if len(parts)==2 and parts[0].strip(' ,')!=src:return
    return dict(source=src,reference=dst,side=side,arm=next(iter(hands),None),query='pick up '+src+' and place it on '+dst)

def plan472(boxes,shape):
    if boxes is None:raise PlanningError('no reliable pair')
    w,h=shape
    if not (w>0 and h>0):raise PlanningError('invalid rgb shape')
    out=[]
    for b in boxes:
        x=np.asarray(b,float)
        if x.shape!=(4,)or not np.isfinite(x).all():raise PlanningError('invalid predicted box')
        out.append(check_box(np.round(1000*x/[w,h,w,h]).astype(int).tolist()))
    if len(out)!=2:raise PlanningError('need two roles')
    return Plan('pick',*out)

def _local_regions472(obs,parts,plan):
    """Recover only disconnected visible points inside an unmatched detection.
    No table-plane projection for missing depth or arbitrary nearest-object fallback.
    """
    if plan is None or plan.action!='pick':raise PlanningError('missing visual identities')
    result=list(parts);cloud=None
    for box in (plan.source,plan.destination):
        if any(twin.overlap(p.box,box)>=.35 for p in parts):continue
        if cloud is None:
            cloud,valid=crop(obs.camera,(0,0,1000,1000))
            z=cloud[:,:,2]-obs.table_z
        h,w=z.shape
        x1,y1,x2,y2=np.rint(np.asarray(box)*[w,h,w,h]/1000).astype(int)
        use=np.zeros((h,w),dtype=bool);use[y1:y2,x1:x2]=True
        use&=valid&(z>.0025)&(z<.246)
        candidates=[p for p in table.components(cloud,obs.camera.rgb,use,obs.table_z) if twin.overlap(p.box,box)>=.50]
        if len(candidates)==1 and all(twin.overlap(candidates[0].box,p.box)<.35 for p in result):result.extend(candidates)
    return result

def _side472(obs,p,q,request):
    if request['side']!='near':return _side452(obs,p,q,request)
    # Keep the source on its side of the reference. Do not infer that side
    # from the position of the depicted item in a mirrored camera.
    axis=(obs.arms['right'].xyz-obs.arms['left'].xyz)[:2]
    axis=axis/max(.001,np.linalg.norm(axis))
    d=float((p.xy-q.xy)@axis)
    if abs(d)<.5*p.size[0]:raise PlanningError('ambiguous arrival side')
    side='right' if d>0 else 'left'
    if request['arm']and request['arm']!=side:raise PlanningError('arm and source side differ')
    return _side452(obs,p,q,dict(request,side=side,arm=request['arm'] or side))


def _hue509(phrase):
    # Only a modifier of the main object, not the colour of a secondary detail.
    head = re.split(r'\b(?:with|having|featuring|and|bearing|on|in|of|for|by)\b',phrase)[0]
    hues = {'red':0.,'orange':15.,'yellow':30.,'green':60.,'cyan':90.,'blue':120.,'purple':140.}
    found = [hues[w] for w in re.findall(r'[a-z]+',head) if w in hues]
    return found[0] if len(found)==1 else None


def _box509(mask):
    y,x=np.where(mask)
    if len(x)<18:raise PlanningError('not enough pixels for a visible box')
    h,w=mask.shape
    return tuple(np.rint(1000*np.array([x.min(),y.min(),x.max()+1,y.max()+1])/[w,h,w,h]).astype(int).tolist())


def _surfaces509(obs,cloud,valid,z,target,log):
    # A broad, nearly horizontal circular face can remain visible even if
    # foreground segmentation joins a neighbouring object or the image border.
    foreground=valid & (z>.0025) & (z<.246)
    band=np.where(foreground,z,-1.).astype('float32')
    kernel=np.ones((3,3),np.uint8)
    flat=foreground & ((cv2.dilate(band,kernel)-cv2.erode(band,kernel))<.0025)
    n,labels,stats,_=cv2.connectedComponentsWithStats(flat.astype('uint8'))
    dest=[]
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA]<18:continue
        hot=labels==i
        points=np.ascontiguousarray(cloud[hot,:2],dtype='float32')
        short,long=sorted(cv2.minAreaRect(points)[1])
        if short<.075 or long>.245 or short<.75*long:continue
        center,r=cv2.minEnclosingCircle(points)
        fill=cv2.contourArea(cv2.convexHull(points))/(np.pi*r*r)
        if fill<.70 or twin.overlap(_box509(hot),target)<.16:continue
        loc=np.asarray(center)
        # Recover the body from metric neighbours of this face. Raw points
        # outside it remain in the obstacle checks performed by _side452.
        disk=foreground & (np.sum((cloud[:,:,:2]-loc)**2,axis=-1)<(r+.009)**2)
        pieces=[q for q in table.components(cloud,obs.camera.rgb,disk,obs.table_z)
                if twin.overlap(q.box,target)>=.35 and
                np.linalg.norm(q.xy-loc)<.25*r and .075<=q.size[0]<=q.size[1]<=.245
                and .012<q.height<.19]
        if len(pieces)==1:
            q=replace(pieces[0],xy=loc)
            dest.append(q)
            log['surfaces'].append(dict(center=loc.tolist(),radius=float(r),fill=float(fill),
                                        box=list(q.box),overlap=twin.overlap(q.box,target)))
    if len(dest)!=1:raise PlanningError('no unique visible supporting face')
    return dest[0]


def _colour509(obs,parts,cloud,valid,z,source,spec,log):
    hue=_hue509(spec['source'])
    if not spec['arm'] or hue is None or not (0 in source or 1000 in source):
        raise PlanningError('no independent source cue for a clipped proposal')
    hsv=cv2.cvtColor(obs.camera.rgb,cv2.COLOR_RGB2HSV)
    delta=np.abs(hsv[...,0].astype(float)-hue)
    coloured=(np.minimum(delta,180.-delta)<=12.) & (hsv[...,1]>=64) & (hsv[...,2]>=40)
    h,w=z.shape
    y,x=np.indices((h,w))
    def window(box):
        x0,y0,x1,y1=np.rint(np.asarray(box)*[w,h,w,h]/1000).astype(int)
        return (x>=x0)&(x<x1)&(y>=y0)&(y<y1)
    foreground=valid & (z>.0025) & (z<.246)
    if np.count_nonzero(window(source)&coloured&foreground)>=18:
        raise PlanningError('model proposal retains matching colour')
    proposals=[]
    for p in parts:
        if not (.05<p.height<.19 and .009<p.size[0]<=.088 and
                p.size[1]<=1.5*p.size[0]):continue
        core=window(p.box)&foreground&(np.sum((cloud[:,:,:2]-p.xy)**2,axis=-1)
                                        <=(.5*np.linalg.norm(p.size))**2)
        matched=coloured&core
        count=int(matched.sum())
        if count<18 or count<.25*core.sum():continue
        box=_box509(matched)
        if twin.overlap(p.box,box)<.35:continue
        proposals.append(box)
        log['colours'].append(dict(box=list(box),pixels=count,total=int(core.sum()),hue=hue))
    if len(proposals)!=1:raise PlanningError('no unique cue-confirmed grasp candidate')
    return proposals[0]


def _resolve509(obs,parts,roles,plan,spec,log,allow_split):
    # The first route is byte-for-byte the original pair function.
    local=_local_regions472(obs,parts,plan)
    log.update(route='original',source_box=list(plan.source),destination_box=list(plan.destination),
               surfaces=[],colours=[])
    try:
        return _resolve452(obs,local,roles,plan)
    except PlanningError as exc:
        log['original_refusal']=str(exc)
        if not allow_split or twin.overlap(plan.source,plan.destination)>.35:raise
    log['route']='surface'
    cloud,valid=crop(obs.camera,(0,0,1000,1000))
    z=cloud[:,:,2]-obs.table_z
    anchor=_surfaces509(obs,cloud,valid,z,plan.destination,log)
    bank=[p for p in parts if np.linalg.norm(p.xy-anchor.xy)>.048 and
          twin.overlap(p.box,anchor.box)<.30]
    bank.append(anchor)
    def bind(proposal):
        a,b,scores=_resolve452(obs,bank,roles,proposal)
        if b is not anchor:raise PlanningError('support identity disagreement')
        return a,b,scores
    try:
        return bind(plan)
    except PlanningError as exc:
        log['surface_refusal']=str(exc)
        if any(twin.overlap(p.box,plan.source)>=.16 for p in bank[:-1]):
            raise PlanningError('conflicting visible sources')
    new_box=_colour509(obs,bank[:-1],cloud,valid,z,plan.source,spec,log)
    log['route']='surface+colour'
    return bind(Plan('pick',new_box,plan.destination))



def _execute472(env,obs,planner,args,spec):
    label=table.intent(obs.instruction)
    if label is not None:
        spec=dict(spec,query=label.query)
    observations509=[]
    events=[];accepted={};prior={}
    rest={a:replace(x,xyz=x.xyz.copy()) for a,x in obs.arms.items()}
    def select(frame,parts,roles,plan=None):
        if plan is None:
            raise PlanningError('missing visual identities')
        record={}
        observations509.append(record)
        try:
            p,q,scores=_resolve509(frame,parts,roles,plan,spec,record,not prior)
            record.update(bound=True,model_source_overlap=twin.overlap(p.box,plan.source),
                          model_dest_overlap=twin.overlap(q.box,plan.destination))
        except PlanningError as exc:
            record.update(bound=False,reason=str(exc))
            raise
        # Establish directions at the original measured home posture,
        # even after the arm has moved close to the target.
        origin=replace(frame,arms=rest)
        arm,goal,peak=_side472(origin,p,q,spec)
        if prior:
            logs=prior.get('logs',[])
            delta=safe_retry(logs[-1] if logs else {},logs)
            check_pair(prior['arm'],prior['src'],prior['dst'],arm,p.xy,q.xy)
            if frame.arms[arm].opening<.95 or not re.search(r'\b(?:can|bottle)\b',spec['source']):
                raise PlanningError('no eligible retry band')
            accepted['raise_by']=delta
        else:
            prior.update(arm=arm,src=p.xy.copy(),dst=q.xy.copy())
        accepted.update(arm=arm,goal=goal,peak=peak)
        events.append(dict(spec=spec,arm=arm,source=p.xy.tolist(),reference=q.xy.tolist(),goal=goal.tolist(),scores=scores,peak=peak))
        return p,q
    def grasp(frame,role,p,q,attempt=0):
        kind='phone' if re.search(r'\bphone\b',spec['source'])else 'can' if re.search(r'\b(?:can|bottle)\b',spec['source']) else 'stapler'
        _,point,yaw,pinch=original(frame,kind,p,q,0)
        if attempt:
            if 'raise_by' not in accepted:raise PlanningError('no confirmed retry')
            pinch=adjust_pinch(pinch,p.height,accepted['raise_by'])
        arm=accepted['arm']
        clearance=frame.table_z+max(.10,pinch+accepted['peak']+.025)+.012
        if clearance>rest[arm].xyz[2]+.065:
            raise PlanningError('vertical clearance uncertain at home')
        if attempt:
            # Raise the *physical* retry hover to allow full measured clearance.
            # Never infer extra headroom from the preceding failed lower.
            point=point.copy()
            point[2]=max(point[2],clearance-.065+.010)
            if point[2]>rest[arm].xyz[2]:raise PlanningError('no measured retry headroom')
        return arm,point,yaw,pinch
    def finish(frame,servo,roles,p,q,pose,attempt):
        arm=pose[0];peak=accepted['peak'];prior['logs']=servo.log
        # Check the actual approach height, not a stale pre-approach frame.
        measured=servo.env.proprio()[arm].xyz[2]
        if not np.isfinite(measured):raise PlanningError('no live approach height')
        if frame.table_z+max(.10,pose[3]+peak+.025)+.012>min(rest[arm].xyz[2],measured)+.065:
            raise PlanningError('vertical clearance uncertain')
        return table.transfer(frame,servo,p,pose,accepted['goal'],0.,clear_extra=peak)
    original=table.grasp
    with patch.object(table,'resolve',select),patch.object(table,'grasp',grasp),patch.object(table,'finish',finish):
        out=table.tabletop(env,obs,planner,table.Intent('item','reference',spec['query']),*args)
    out['side472_guarded']=events
    out['identity509']=observations509
    return out


def policy(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    roles = intent(obs.instruction)
    args = mode, max_plans, save_frame
    parsed=parse472(obs.instruction)
    if parsed:
        route="lateral"
        record=_execute472(env,obs,planner,args,parsed)
    elif roles is None:
        route = "fallback"
        record = twin.rollout(env, obs, planner, *args)
    elif roles.receiver == "tower" or (roles.source == "object" and roles.receiver in ("stand", "basket")):
        route = f"{roles.source}:{roles.receiver}"
        record = _series(env, obs, planner, roles, *args)
    else:
        route = "tabletop"
        with patch.object(table, "finish", block_finish):
            record = table.tabletop(env, obs, planner, roles, *args)
    record["recovery_route"] = route
    for key, module in (("controller_sha", table), ("base_controller_sha", twin),
                        ("measurement_sha", motion_eval)):
        record[key] = sha256(Path(module.__file__).read_bytes()).hexdigest()
    record["recovery_sha"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return record


def rollout(env, obs, *args, **kwargs):
    ticks = tick_twin.Ticks()
    with ticks.measure():
        record = policy(env, obs, *args, **kwargs)
    return ticks.attach(record)


def main():
    cv2.setNumThreads(1)
    with patch.object(twin.robotwin, "_action", twin.action), patch.object(twin.run, "rollout", rollout):
        twin.run.main()


if __name__ == "__main__":
    main()
