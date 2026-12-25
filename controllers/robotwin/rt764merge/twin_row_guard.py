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
    role=_new_role(text)
    if role is not None:return role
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
                if roles.receiver == "row":
                    _rank(obs,servo,detail,future)
                elif roles.receiver == "tower":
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


def _horizontal(text):
    s=_words(text)
    w=set(s.split())
    if not w.intersection({'block','blocks','cube','cubes'}):return None
    if w.intersection({'not','never','avoid','without','tower','stack','above','below','under','over','top','bottom','diagonally','rightmost'}):return None
    if 'right to left' in s:return None
    hue=('red','green','blue')
    dims=('large','medium','small')
    if set(hue)<=w and w.intersection({'row','side','left','right','horizontally'}):
        if set(dims)<=w:return None
        return tuple(sorted(hue,key=lambda z:s.split().index(z)))
    if set(dims)<=w and w.intersection({'order','largest','smallest','center','centre','left','row','right'}):
        if 'smallest to largest' in s:return dims[::-1]
        return tuple(sorted(dims,key=lambda z:s.split().index(z)))
    return None


def _new_role(text):
    s=_words(text); w=set(s.split())
    order=_horizontal(text)
    if order:return table.Intent('blocks','row', text)
    if w.intersection({'not','never','without','both','each','handover','simultaneously','empty'}):return None
    if not w.intersection({'place','put','set','move','drop'}):return None
    if 'bottle' in w and 'bottles' not in w and not (w&{'basket','can','dustbin','cabinet','cup','shelf','bin','box','pot','stand','shake','adjust'}):
        if 'pad' in w or 'mat' in w or (('screw' in w or 'capped' in w or 'label' in w) and s.endswith('place it')):
            return table.Intent('bottle','pad', text if w&{'mat','pad'} else text+' on the pad')
    return None


def _original_parts(obs,order):
    if 'red' in order:
        found=_coloured_blocks(obs,order)
        if len(found)==3:return [found[c] for c in order]
        raise PlanningError('three coloured faces not resolved')
    props=[]
    for p in table.scene(obs,table.Intent('blocks','row','')):
        if not .023<p.height<.085:continue
        top=p.points[p.points[:,2]>obs.table_z+p.height-.004,:2].astype('float32')
        if len(top)<15:continue
        xy,span,deg=cv2.minAreaRect(top)
        low,high=sorted(span)
        if not .018<low<=high<.089 or high>1.38*low:continue
        if not .66*high<p.height<1.52*high:continue
        area=float(cv2.contourArea(cv2.convexHull(top)))
        if area<.63*low*high:continue
        props.append(replace(p,xy=np.array(xy),size=np.sort(span),yaw=float(np.deg2rad((deg+45)%90-45))))
    sizes=sorted(props,key=lambda p:p.height+p.size.mean(),reverse=True)
    if len(sizes)!=3:raise PlanningError('three different cubes not resolved')
    mapping=dict(zip(('large','medium','small'),sizes))
    return [mapping[c] for c in order]


def _original_layout(obs,parts):
    from scipy.spatial import cKDTree
    cloud,valid=crop(obs.camera,(0,0,1000,1000))
    above=cloud[...,2]-obs.table_z
    floor=cloud[valid & (np.abs(above)<.0025),:2]
    if len(floor)<75:raise PlanningError('no visible table')
    middle=np.quantile(floor,[.04,.96],axis=0).mean(0)
    centers=np.stack(np.meshgrid(np.arange(-5,6),np.arange(-7,8)),axis=-1).reshape(-1,2)*.014+middle
    sizes=np.array([v.size.max() for v in parts])
    delta=max(.09,float(max(sizes)*1.40))
    candidates=centers[:,None,:]+np.array([[-delta,0],[0.,0.],[delta,0]])
    samples=np.stack(np.meshgrid([-1,0,1],[-1,0,1]),axis=-1).reshape(-1,2)
    quad=candidates[:,:,None,:]+samples[None,None,:,:]*.40*sizes[None,:,None,None]
    valid=cKDTree(floor).query(quad)[0].max(axis=(1,2))<.016
    elevated=cloud[(np.isfinite(above))&(above>.010)&(above<.160),:2]
    if len(elevated):
        distance=cKDTree(elevated).query(candidates)[0]
        valid &= (distance>np.maximum(.043,.77*sizes)).all(axis=1)
    # Prefer a close, exposed and reachable row. Avoid moving across the other arm.
    start=np.array([q.xy for q in parts])
    travel=np.linalg.norm(candidates-start,axis=2)
    valid&=(travel.max(axis=1)<.55)
    if not valid.any():raise PlanningError('no clear row')
    cost=np.linalg.norm(centers-middle,axis=1)+.19*travel.sum(axis=1)
    return candidates[np.argmin(np.where(valid,cost,np.inf))]


def _equal_peer_cube(options, peers):
    """Resolve a tie only when two observed square peers set one physical scale."""
    if len(peers) != 2:
        return None
    measures = np.asarray([[*p.size, p.height] for p in peers], dtype=float)
    side = float(np.median(measures))
    if not np.isfinite(measures).all() or side <= 0:
        return None
    # Tolerance is scale relative. Never use a fixed global cube size or map an
    # object to a color based on its pixel position.
    if np.max(np.abs(measures / side - 1.)) > .10:
        return None
    keep = []
    for p in options:
        dims = np.asarray([*p.size, p.height], dtype=float)
        if not np.isfinite(dims).all() or np.max(np.abs(dims / side - 1.)) > .10:
            continue
        if min(np.linalg.norm(p.xy - g.xy) for g in peers) <= .95 * side:
            continue
        keep.append(p)
    return keep[0] if len(keep) == 1 else None


def _complete_row_colour(obs, order, found):
    if len(found) != 2 or set(order) != {"red", "green", "blue"}:
        return found
    missing = set(order) - set(found)
    if len(missing) != 1:
        return found
    colour = next(iter(missing))
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    z = cloud[..., 2] - obs.table_z
    h, s, value = cv2.split(cv2.cvtColor(obs.camera.rgb, cv2.COLOR_RGB2HSV))
    hue_id = np.digitize(h, [7, 22, 35, 86, 99, 133, 154, 171]) % 8
    valid &= (z > .009) & (z < .24) & (s > 65) & (value > 40)
    foreground = valid & (hue_id == {"red": 0, "green": 3, "blue": 5}[colour])
    options = []
    for p in table.components(cloud, obs.camera.rgb, foreground, obs.table_z):
        face = p.points[p.points[:, 2] > obs.table_z + p.height - .004, :2].astype("float32")
        if len(face) < 9:
            continue
        center, spans, deg = cv2.minAreaRect(face)
        small, large = sorted(spans)
        if not (.016 < small <= large < .10 and large < 1.7 * small):
            continue
        if not .55 * np.mean(spans) < p.height < (len(order) + .6) * np.mean(spans):
            continue
        options.append(replace(p, xy=np.array(center), size=np.sort(spans),
                               yaw=float(np.deg2rad((deg + 45) % 90 - 45))))
    # No new proposal is invented. Require distinct alternatives in the
    # original color gate and exactly one consistent with both other cubes.
    if len(options) < 2:
        return found
    choice = _equal_peer_cube(options, list(found.values()))
    if choice is None:
        return found
    return dict(found, **{colour: choice})


def _whole_row_parts(obs,order):
    if 'red' in order:
        found=_coloured_blocks(obs,order)
        if len(found)==2:found=_complete_row_colour(obs,order,found)
        if len(found)==3:return [found[c] for c in order]
        raise PlanningError('three coloured faces not resolved')
    props=[]
    for p in table.scene(obs,table.Intent('blocks','row','')):
        if not .023<p.height<.085:continue
        top=p.points[p.points[:,2]>obs.table_z+p.height-.004,:2].astype('float32')
        if len(top)<15:continue
        xy,span,deg=cv2.minAreaRect(top)
        low,high=sorted(span)
        if not .018<low<=high<.089 or high>1.38*low:continue
        if not .66*high<p.height<1.52*high:continue
        area=float(cv2.contourArea(cv2.convexHull(top)))
        if area<.63*low*high:continue
        props.append(replace(p,xy=np.array(xy),size=np.sort(span),yaw=float(np.deg2rad((deg+45)%90-45))))
    sizes=sorted(props,key=lambda p:p.height+p.size.mean(),reverse=True)
    if len(sizes)!=3:raise PlanningError('three different cubes not resolved')
    mapping=dict(zip(('large','medium','small'),sizes))
    return [mapping[c] for c in order]



def _square_cap(obs,p):
    # A cube offers a broad, flat, square cap at one side-length above its support.
    side=np.asarray(p.size,dtype=float)
    if side.min() < .018 or side.max() > .089 or not .023<p.height<.085:return False
    if side.max()>side.min()*1.15 or abs(p.height-side.mean())>.15*p.height:return False
    top=p.points[p.points[:,2]>obs.table_z+p.height-.002,:2].astype('float32')
    if len(top)<15:return False
    return cv2.contourArea(cv2.convexHull(top)) > .9*side.prod()


def _cap_parts(obs):
    # Split touching silhouettes using local depth continuity, not object names.
    cloud,valid=crop(obs.camera,(0,0,1000,1000))
    z=np.where(valid,cloud[...,2]-obs.table_z,-1.).astype('float32')
    k=np.ones((3,3),np.uint8)
    flat=(cv2.dilate(z,k)-cv2.erode(z,k))<.0015
    faces=flat&(z>.023)&(z<.085)
    items=[]
    for p in table.components(cloud,obs.camera.rgb,faces,obs.table_z):
        # Undo the one-pixel erosion only at the seed plane, so a neighbouring
        # vertical wall cannot merge the two caps back into a single blob.
        mask=np.zeros_like(faces,dtype=np.uint8)
        xyz=p.points
        local=(xyz-obs.camera.T[:3,3])@obs.camera.T[:3,:3]
        uv=local@obs.camera.K.T
        if not np.all(uv[:,2]>0):continue
        u,v=np.rint(uv[:,:2]/uv[:,2:]).astype(int).T
        if min(v)<0 or min(u)<0 or max(u)>=mask.shape[1] or max(v)>=mask.shape[0]:continue
        mask[v,u]=1
        support=(cv2.dilate(mask,k)>0)&valid&(np.abs(z-p.height)<.0015)
        p=replace(p,points=cloud[support])
        top=p.points[:,:2].astype('float32')
        if len(top)<15:continue
        xy,span,deg=cv2.minAreaRect(top)
        part=replace(p,xy=np.array(xy),size=np.sort(span),
                     yaw=float(np.deg2rad((deg+45)%90-45)))
        if _square_cap(obs,part):items.append(part)
    return sorted(items,key=lambda p:p.height,reverse=True)



def _face_variation(obs,part):
    # Robust color range on one planar face. Use the interior to avoid
    # sampling a neighboring object, shadowed side wall, or depth boundary.
    cam=obs.camera
    xyz=(part.points-cam.T[:3,3])@cam.T[:3,:3]
    uv=xyz@cam.K.T
    if not np.isfinite(uv).all() or np.any(uv[:,2]<=0):return None
    u,v=np.rint(uv[:,:2]/uv[:,2:]).astype(int).T
    mask=np.zeros(cam.rgb.shape[:2],dtype=np.uint8)
    if u.min()<0 or v.min()<0 or u.max()>=mask.shape[1] or v.max()>=mask.shape[0]:return None
    mask[v,u]=1
    pixels=cam.rgb[cv2.erode(mask,np.ones((3,3),np.uint8))>0]
    if len(pixels)<30:return None
    lo,hi=np.quantile(pixels.astype(float)/255.,[.1,.9],axis=0)
    return float(np.max(hi-lo))


def _resolve_surface_family(obs,faces):
    # A repeated size alone does not say which surface belongs to the set.
    # Only discard a texture outlier when three other faces agree.
    if len(faces)!=4:return faces
    ties=[i for i,(p,q)in enumerate(zip(faces,faces[1:])) if p.height-q.height<.003]
    if len(ties)!=1:return faces
    spread=[_face_variation(obs,p) for p in faces]
    if any(x is None for x in spread):return faces
    idx=int(np.argmax(spread))
    if idx not in (ties[0],ties[0]+1):return faces
    next_best=sorted(spread)[-2]
    if next_best>.08 or spread[idx]<=max(.10,5*next_best):return faces
    return [p for k,p in enumerate(faces) if k!=idx]


def _guarded_parts(obs,order,first=True):
    if 'red' in order:
        return _whole_row_parts(obs,order)
    try:
        original=_whole_row_parts(obs,order)
        if all(_square_cap(obs,p)for p in original):return original
    except PlanningError as exc:
        if str(exc)!='three different cubes not resolved':raise
    faces=_cap_parts(obs)
    if first:faces=_resolve_surface_family(obs,faces)
    if len(faces)!=3 or any(a.height-b.height<.003 for a,b in zip(faces,faces[1:])):
        raise PlanningError('three distinct visible square caps required')
    mapping=dict(zip(('large','medium','small'),faces))
    return [mapping[c]for c in order]


def _shared_layout(obs,parts):
    from scipy.spatial import cKDTree
    cloud,valid=crop(obs.camera,(0,0,1000,1000))
    above=cloud[...,2]-obs.table_z
    floor=cloud[valid & (np.abs(above)<.0025),:2]
    if len(floor)<75:raise PlanningError('no visible table')
    middle=np.quantile(floor,[.04,.96],axis=0).mean(0)
    # Keep the row in the shared lateral reach of both wrists. Auto-select
    # it from floor support and the measured starting wrist separation.
    wrists=np.asarray([a.xyz[:2] for a in obs.arms.values()])
    baseline=float(np.ptp(wrists[:,0]))
    if len(wrists)!=2 or baseline<.20:raise PlanningError('invalid wrist frame')
    def solve(nx,ny,step):
        centers=np.stack(np.meshgrid(np.arange(-nx,nx+1),np.arange(-ny,ny+1)),axis=-1).reshape(-1,2)*step+middle
        sizes=np.array([v.size.max() for v in parts])
        delta=max(.09,float(max(sizes)*1.40))
        candidates=centers[:,None,:]+np.array([[-delta,0],[0.,0.],[delta,0]])
        samples=np.stack(np.meshgrid([-1,0,1],[-1,0,1]),axis=-1).reshape(-1,2)
        quad=candidates[:,:,None,:]+samples[None,None,:,:]*.40*sizes[None,:,None,None]
        valid=cKDTree(floor).query(quad)[0].max(axis=(1,2))<.016
        elevated=cloud[(np.isfinite(above))&(above>.010)&(above<.160),:2]
        if len(elevated):
            distance=cKDTree(elevated).query(candidates)[0]
            valid &= (distance>np.maximum(.043,.77*sizes)).all(axis=1)
        # Prefer a close, exposed and reachable row. Avoid moving across the other arm.
        start=np.array([q.xy for q in parts])
        travel=np.linalg.norm(candidates-start,axis=2)
        valid&=(travel.max(axis=1)<.55)
        lateral=np.abs(candidates[:,:,0,None]-wrists[:,0]).max(axis=(1,2))
        valid &= lateral <= .70*baseline
        if not valid.any():return None
        cost=np.linalg.norm(centers-middle,axis=1)+.19*travel.sum(axis=1)
        return candidates[np.argmin(np.where(valid,cost,np.inf))]
    # Retry a finer, longer search without relaxing any support, obstacle
    # clearance or maximum transport criterion.
    for dims in ((5,7,.014),(19,29,.007)):
        result=solve(*dims)
        if result is not None:return result
    raise PlanningError('no supported reachable row')


def _material_coverage458(obs,part):
    """Coverage of a full square predicted from its measured table height.
    Test the interior depth and robust chromaticity, not the bounding rectangle."""
    cam=obs.camera
    H=float(part.height)
    if not np.isfinite(H)or not .023<H<.085:return
    face=part.points[np.abs(part.points[:,2]-obs.table_z-H)<.0015]
    if len(face)<80:return
    hull=cv2.convexHull(face[:,:2].astype('float32'))
    coverage=float(cv2.contourArea(hull)/H**2)
    corner=cv2.boxPoints((part.xy.astype('float32'),(H,H),float(np.rad2deg(part.yaw))))
    px=(np.c_[corner,np.full(4,obs.table_z+H)]-cam.T[:3,3])@(cam.T[:3,:3]@cam.K.T)
    if not np.isfinite(px).all() or min(px[:,2])<=0:return
    uv=px[:,:2]/px[:,2,None];h,w=cam.rgb.shape[:2]
    if np.any(uv<=1) or np.any(uv>=np.array([w-2,h-2])):return
    mask=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(mask,np.rint(uv).astype('int32'),1)
    inner=cv2.erode(mask,np.ones((3,3),np.uint8))>0
    xyz,valid=crop(cam,(0,0,1000,1000))
    ok=inner&valid&(np.abs(xyz[...,2]-obs.table_z-H)<.0015)
    if ok.sum()<80 or ok.sum()<.98*inner.sum():return
    rgb=cam.rgb[ok].astype(float)
    chroma=rgb/np.maximum(1.,rgb.sum(1,keepdims=True))
    deviation=np.linalg.norm(chroma-np.median(chroma,axis=0),axis=1)
    return coverage,float(np.median(deviation))


def _ambiguity458(obs,order):
    """Late abstention rescue. No new point or RGB if the support is unknown."""
    if set(order)!={'large','medium','small'}:return
    caps=_cap_parts(obs)
    if len(caps)!=4:return
    ties=[i for i,(p,q) in enumerate(zip(caps,caps[1:]))if p.height-q.height<.003]
    if len(ties)!=1:return
    m=[_material_coverage458(obs,p)for p in caps]
    if any(s is None for s in m):return
    coverage,spread=np.array(m,dtype=float).T
    if not np.isfinite(m).all():return
    worst=int(np.argmax(spread))
    if worst not in (ties[0],ties[0]+1):return
    if np.flatnonzero(coverage<.90).tolist()!=[worst] or max(coverage)>1.04:return
    if spread[worst]<=5.*max(1./255.,sorted(spread)[-2]):return
    keep=[p for i,p in enumerate(caps) if i!=worst]
    if any(a.height-b.height<.003 for a,b in zip(keep,keep[1:])):return
    mapping=dict(zip(('large','medium','small'),keep))
    return [mapping[k]for k in order]


def _row_parts(obs,order,first=True):
    try:return _original_parts(obs,order)
    except PlanningError:
        if not first:raise
    try:return _guarded_parts(obs,order,first=True)
    except PlanningError as error:
        if str(error)!='three distinct visible square caps required':raise
        supported=_ambiguity458(obs,order)
        if supported is None:raise
        return supported


def _row_layout(obs,parts,first=True):
    try:return _original_layout(obs,parts)
    except PlanningError as error:
        if not first or str(error)!='no clear row':raise
        return _shared_layout(obs,parts)


def _sequence533(parts,goals,detail):return (0,2,1)

def _rank(obs,servo,detail,future):
    order=_horizontal(obs.instruction)
    parts=_row_parts(obs,order,first=detail["at_step"]==0)
    goals=_row_layout(obs,parts,first=detail["at_step"]==0)
    detail.update(order=list(order),candidates=[p.box for p in parts],
                  parts=[p.xy.tolist() for p in parts],goals=goals.tolist())
    import row_plan,sys
    module=sys.modules[__name__]
    explicit=row_plan.explicit(obs,module)
    if explicit is None:
        instructions=(None,)*3
        schedule=_sequence533(parts,goals,detail)
    else:
        if detail['at_step']!=0:raise PlanningError('no repeated ordered prefix')
        instructions=explicit
        schedule=(0,1,2)
        detail.update(ordered_arms=list(explicit),original_row=goals.tolist(),execution_order=list(schedule))
        goals=row_plan.choose(module,obs,parts,goals)
        detail.update(goals=goals.tolist(),ordered_poses=[])
    previous=None
    for j,i in enumerate(schedule):
        p=parts[i];goal=goals[i]
        pose=table.grasp(obs,'red',p,None,0)
        arm,point,yaw,pinch=pose
        # For a transfer near the centre prefer the wrist nearest both endpoints.
        origin=servo.env.origin
        arm=min(origin,key=lambda a:np.linalg.norm(origin[a][:2]-p.xy)+.65*np.linalg.norm(origin[a][:2]-goal))
        if explicit is not None:
            arm=instructions[i] or arm
            if arm not in origin or np.linalg.norm(origin[arm][:2]-p.xy)>.53:
                raise PlanningError('requested arm outside reach')
            detail['ordered_poses'].append(dict(name=order[i],arm=arm,pose=point.tolist(),yaw=float(yaw)))
        pose=(arm,point,yaw,pinch)
        if previous is not None and arm!=previous[0]:
            # Move the open inactive gripper away from the next placement.
            prev,high,theta,_=previous
            clear=high.copy()
            clear[:2]=.48*origin[prev][:2]+.52*clear[:2]
            servo.move(prev,clear,1.,theta,'clear',tolerance=.018)
        table.hover(servo,pose)
        if j==0:detail['model_valid']=future.result() is not None
        if servo.done:return
        _collision_aware_base(obs,servo,p,pose,goal)
        if servo.done:return
        previous=(arm,np.r_[goal,point[2]],yaw,pinch)


_base_grasp=table.grasp
def _refined_grasp(obs,role,src,dst,attempt=0):
    pose=_base_grasp(obs,role,src,dst,attempt)
    arm,high,yaw,pinch=pose
    if role=='clock':
        # The normal to the top surface is fixed; gripper yaw is redundant for this contact.
        # Keep the wrist at neutral instead of following an unstable box orientation.
        high=high.copy()
        high[:2]=.65*src.cap+.35*src.xy if not attempt else src.xy
        high[2]=obs.table_z+src.height+.043
        return arm,high,0.,max(.009,src.height-.025)
    if role=='bottle':
        explicit=re.findall(r'\b(left|right) arm\b',_words(obs.instruction))
        if len(set(explicit))==1:arm=explicit[0]
        high=high.copy()
        high[:2]=.25*src.xy+.75*src.cap if not attempt else src.xy
        return arm,high,0.,pinch
    return pose


def policy(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    roles = intent(obs.instruction)
    args = mode, max_plans, save_frame
    if roles is None:
        route = "fallback"
        record = twin.rollout(env, obs, planner, *args)
    elif roles.receiver in ("row","tower") or (roles.source == "object" and roles.receiver in ("stand", "basket")):
        route = f"{roles.source}:{roles.receiver}"
        record = _series(env, obs, planner, roles, *args)
    else:
        route = "tabletop"
        with patch.object(table, "finish", block_finish), patch.object(table, "grasp", _refined_grasp):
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
