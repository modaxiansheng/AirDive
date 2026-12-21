"""Offline source and lift diagnostics. No controller, I/O or simulator imports.

The caller verifies receipt/audit binding and any separate post359 files. The
audit has a reset frame at index 0. All reported command indices are one-based.
"""
import math
import re


def _xyz(v):
    try:
        if len(v) == 3 and all(math.isfinite(x) for x in v):
            return tuple(float(x) for x in v)
    except (TypeError, ValueError):
        pass
    return None


def _bowls(frame):
    # Stock and object-variation names. Never match a support or ramekin.
    return {k: _xyz(v) for k, v in (frame.get('objects') or {}).items()
            if re.fullmatch(r'(?:akita_)?black_bowl(?:_\d+)?', k)}


def _match(point, positions):
    p = _xyz(point)
    if p is None or not positions or None in positions.values():
        return None, None, None
    distances = sorted((math.dist(p[:2], v[:2]), k) for k,v in positions.items())
    best, key = distances[0]
    gap = distances[1][0] - best if len(distances)>1 else None
    # Compare in metres, before formatting any distances for display.
    unique = gap is None or distances[1][0] >= best + .010
    return key if best <= .035 and unique else None, best*1000, None if gap is None else gap*1000


def _selection(c, target, pos):
    chosen, distance, gap = _match(c.get('source'), pos)
    alternatives = c.get('candidates')
    label = ('unknown' if chosen is None or target not in pos else
             'correct' if chosen==target else 'wrong')
    out = dict(selection=label, selected_id=chosen, source_error_mm=distance,
               source_gap_mm=gap, candidate_count=None, target_covered=None,
               other_covered=None, candidates_unknown=None)
    if alternatives is not None:
        out['candidate_count'] = len(alternatives)
        if target in pos and None not in pos.values():
            ids = [_match(x,pos)[0] for x in alternatives]
            out.update(target_covered=target in ids,
                       other_covered=any(k and k!=target for k in ids),
                       candidates_unknown=ids.count(None))
    return out


def _phase(cmd, stage):
    """First contiguous run, not the last run or a retry."""
    start = next((i for i,z in enumerate(cmd) if z.get('stage')==stage), None)
    if start is None:
        return None,None
    stop = start+1
    while stop<len(cmd) and cmd[stop].get('stage')==stage:
        stop += 1
    return start+1,stop


def _motion(cmd, frames, target, pos):
    first, g = _phase(cmd,'grasp')
    l0, l = _phase(cmd,'lift')
    out = dict(first_grasp_step=first, grasp_end=g, lift_end=l, held='missing',
               target_held=None, other_held=None, hand_dz_mm=None,
               target_dz_mm=None, target_relative_mm=None, other_id=None,
               other_dz_mm=None, other_relative_mm=None)
    if g is None or l is None or g>=l0 or l>=len(frames) or target not in pos:
        return out
    a,b = frames[g],frames[l]
    if _xyz(a.get('eef')) is None or _xyz(b.get('eef')) is None:
        return out
    pa,pb = _bowls(a),_bowls(b)
    if pa.keys()!=pos.keys() or pb.keys()!=pos.keys() or None in (*pa.values(),*pb.values()):
        return out
    def delta(v,w):
        return [x-y for x,y in zip(v,w)]
    hand = delta(b['eef'],a['eef'])
    out['hand_dz_mm'] = 1000*hand[2]
    def measure(k):
        moved = delta(pb[k],pa[k])
        slip = math.dist(moved,hand)
        return (moved[2]>=.040 and slip<=.040), moved[2]*1000, slip*1000
    th, out['target_dz_mm'], out['target_relative_mm'] = measure(target)
    others = {k:measure(k) for k in pos if k!=target}
    if others:
        # Report one representative non-target, prioritising any carried bowl.
        key = min(others,key=lambda k:(not others[k][0],others[k][2],k))
        out.update(other_id=key,other_dz_mm=others[key][1],other_relative_mm=others[key][2])
    if hand[2] >= .060:
        oh = any(m[0] for m in others.values())
        out.update(target_held=th, other_held=oh,
                   held=('both' if th and oh else 'correct' if th else 'wrong' if oh else 'empty'))
    return out


def _compare(cmd, ref):
    out = dict(first_diff_step=None, first_diff_kind='missing', first_diff_stage=None,
               original_diff_stage=None, before_grasp=None, original_first_grasp_step=None,
               stopped_first=None)
    if ref is not None:
        out['original_first_grasp_step'] = _phase(ref,'grasp')[0]
    if cmd is None or ref is None:
        return out
    n = min(len(cmd),len(ref))
    for i in range(n):
        if not cmd[i].get('bytes') or not ref[i].get('bytes'):
            return out
        if cmd[i]['bytes'] != ref[i]['bytes']:
            out['first_diff_kind'] = 'command'
            break
    else:
        if len(cmd)==len(ref):
            out.update(first_diff_kind='same',before_grasp=False)
            return out
        i = n
        out.update(first_diff_kind='termination',stopped_first='current' if i==len(cmd) else 'original')
    # No grasp in a stopped arm means no close command was issued there.
    def stage(stream):
        return stream[i].get('stage') if i<len(stream) else 'terminal'
    def before(stream):
        return not any(z.get('stage')=='grasp' for z in stream[:i+1])
    out.update(first_diff_step=i+1,first_diff_stage=stage(cmd),original_diff_stage=stage(ref),
               before_grasp=before(cmd) and before(ref))
    return out


def score(receipt, audit, original_audit):
    """Return scalar fields even for failures, missing phases and early stops.

    selection compares the final planned source to initial bowl centres in XY.
    Coverage applies the same identity test to every primary-frame candidate.
    held uses 357/359 motion from closure end through first lift end. A lift
    below 60 mm is unscorable. post359 outcomes never change native success.
    """
    r = receipt or {}
    frames = (audit or {}).get('frames') or []
    cmd = (audit or {}).get('commands')
    ref = (original_audit or {}).get('commands')
    target = r.get('target')
    pos = _bowls(frames[0]) if frames else {}
    post = r.get('post') or {}
    out = dict(status=r.get('status'),success=r.get('success'),steps=r.get('steps'),
               issued_steps=None if cmd is None else len(cmd), target=target,
               predicate_held=post.get('predicate_held'),final_predicate=post.get('final_predicate'),
               verified_withdrawal=post.get('verified_withdrawal'),stable=post.get('stable'),
               post_reason=post.get('reason'),post_error=post.get('error'))
    out.update(_selection(r.get('control') or {},target,pos))
    out.update(_motion(cmd or [],frames,target,pos))
    out.update(_compare(cmd,ref))
    return out
