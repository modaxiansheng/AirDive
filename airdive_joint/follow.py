import re
from unittest.mock import patch
import numpy as np
from airdive_v3 import bowls,fixtures as f
from airdive_transfer import bowls as bt, fixtures as ft
from . import repair

def intent(text):
    text=' '.join(text.casefold().strip(' .').split())
    m=re.fullmatch(r"(?:please )?(?:slide )?open (?:the )?top (?:layer of (?:the )?)?drawer and (?:then )?(?:put|place) (?:the )?(bowl|cream cheese(?: box)?) (?:inside(?: it)?|in(?:to)? (?:it|the drawer))",text)
    if m:return 'bowl' if m[1]=='bowl' else 'packet'

def recover(obs,s,text,events):
    mode=intent(text)
    if not mode or s.done or s.env.steps!=0 or not np.isfinite(obs.table_z):return False
    xyz,rgb=f._scene(obs)
    bars=f.handles(obs)
    if len(bars)!=3:
        cab=ft._cabinet(xyz)
        if cab is None:return False
        bars=np.asarray(cab[2])+[0,0,obs.table_z]
    bars=np.asarray(bars)
    if not np.isfinite(bars).all() or np.ptp(bars[:,1])>.018 or np.ptp(bars[:,0])>.012:return False
    if not np.all((np.diff(bars[:,2])>.05)&(np.diff(bars[:,2])<.086)):return False
    v=-np.sign(np.median(bars[:,1]))
    if not v:return False
    radius=None
    if mode=='packet':
        item=f._packet(xyz,rgb)
        if item is None:return False
        item+=np.r_[0.,0.,obs.table_z]
    if mode=='bowl':
        if len(f.handles(obs))==3 and bowls.locate(obs)['bowl']:return False
        scene=bowls.locate(obs)
        sizes=bt._augment(scene,obs,'bowl')
        if len(scene['bowl'])!=1 or not sizes:return False
        item=scene['bowl'][0]
        radius=sizes.get(tuple(item))
        if radius is None or not .07<radius<.10:return False
    if not np.isfinite(item).all() or not .004<item[2]-obs.table_z<.115:return False
    if not .135<bars[2,2]-obs.table_z<.25:return False
    if np.linalg.norm(bars[2,:2]-item[:2])<.08:return False
    events.append(dict(mode=mode,bars=bars.tolist(),radius=radius,source=item.tolist()))
    with patch.object(f,'handles',lambda scene:bars.copy()):
        if not f.drawer(obs,s,'open the top drawer'):return False
    if s.done:return True
    pull=next((p for p in reversed(s.log) if p['phase']=='pull drawer'),None)
    if not pull:return True
    h=np.array(pull['actual'])
    travel=(h[1]-bars[2,1])*v
    events.append(dict(extension=travel,aperture=pull['aperture']))
    if not .110<travel<.205 or not .07<pull['aperture']<.65:return True
    centre=np.r_[h[0],h[1]-v*.5*travel,h[2]]
    if mode=='packet':
        fresh=s.env.observe()
        src=f._packet(*f._scene(fresh))
        if src is None or not np.isfinite(src).all():return True
        src[2]+=fresh.table_z
        events.append(dict(fresh=src.tolist()))
        if np.linalg.norm(src-item)>.018:return True
        src[2]=max(src[2],obs.table_z+.012)
        return repair.carry(s,src,centre+[0,0,.05],'packet')
    angle=.62*v
    off=(radius-.008)*np.r_[-np.sin(angle)*v,np.cos(angle)*v,0.]
    start=item+off-[0,0,.026]
    high=h[2]+.165
    end=centre+off+[0,0,.044]
    def arm(p,g,label,**kw):f._move(s,p,g,label,angle,**kw)
    edge=start.copy()
    edge[1]=h[1]+v*.085
    edge[0]=min(h[0]-.17,edge[0])
    arm([*edge[:2],high],1,'above bowl')
    arm(edge+[0,0,.054],1,'pass cabinet')
    arm(start,1,'pinch point',tolerance=.004)
    arm(start,0,'grasp rim',dwell=12)
    aisle=start+[-.006,.085*v,.010]
    arm(aisle,0,'clear drawer')
    arm([*aisle[:2],high],0,'lift bowl')
    if s.done or not .04<s.env.proprio()['right'].opening<.56:return True
    end+=np.array([0,-.030*v,.04])
    arm([*end[:2],high],0,'above drawer')
    arm(end,0,'place bowl',limit=18)
    arm(end,1,'release bowl',dwell=20)
    return True


def evaluate(obs,servo,text,events,route):
    # Use the same public fixture entry in both cases. The preview can
    # interrupt the added handler with Hover at the first commanded waypoint.
    from . import combo
    original=f.drawer
    def dispatch(frame,control,words):
        if intent(words):
            count=len(events)
            with patch.object(f,'drawer',original):
                if recover(frame,control,words,events):return True
            if len(events)!=count:raise RuntimeError('interrupted fallback')
        return original(frame,control,words)
    with patch.object(f,'drawer',dispatch):
        return combo.execute(obs,servo,True,events,route)
