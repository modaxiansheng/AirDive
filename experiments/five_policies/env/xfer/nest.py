"""First nest two dishes, confirm the elevated rim, then pinch below the seam."""
import re
import numpy as np
from airdive_v3 import bowls,view
import shallow

def parse(text):
    match=re.fullmatch(r'stack the (left|right) bowl on the (left|right) bowl and (?:place|put) them (?:in|into) the tray',text)
    if match and match[1]!=match[2]:return match[1]

def arrange(obs,side):
    items=sorted(bowls.locate(obs)['bowl'],key=lambda p:p[1])
    tray=shallow.locate(obs)
    if len(items)!=2 or tray is None or side not in ('left','right'):return
    if items[1][1]-items[0][1]<.13:return
    if not all(.035<p[2]-obs.table_z<.073 and np.any(abs(p[:2]-tray['xy'])>tray['size']/2+.061) for p in items):return
    if abs(items[1][2]-items[0][2])>.008:return
    if side=='right':items.reverse()
    return *items,tray

def confirm(obs,src,dst,stats):
    rims=bowls.locate(obs)['bowl']
    stats.update(visible=[b.tolist() for b in rims])
    if len(rims)!=1:return
    p=rims[0]
    step=float(p[2]-dst[2])
    drift=float(np.linalg.norm(p[:2]-dst[:2]))
    stats.update(rise=step,drift=drift)
    if .009 < step < .075 and drift<.035 and np.linalg.norm(p[:2]-src[:2])>.1:
        return np.r_[.5*(p[:2]+dst[:2]),dst[2]]

def move(obs,servo,side,events,save):
    y=obs.arms['right'].xyz[1]
    def clear():
        servo.move('right',np.r_[-.315,y,obs.table_z+.29],1.,0.,'uncover',limit=24,tolerance=.015)
    clear()
    if servo.done:return
    initial=view.overhead(servo.env,obs)
    save('initial',initial)
    pair=arrange(initial,side)
    if pair is None:
        events.append(dict(reject='unresolved pair or tray'))
        return
    src,dst,tray=pair
    item=dict(side=side,source=src.tolist(),support=dst.tolist(),tray=tray['xy'].tolist())
    events.append(item)
    bowls.transfer(servo,src,dst,side=-1,yaw=np.pi/2)
    if servo.done:return
    clear()
    if servo.done:return
    top=view.overhead(servo.env,obs)
    save('after_stack',top)
    target=shallow.locate(top)
    bottom=confirm(top,src,dst,item)
    if bottom is None or target is None or np.linalg.norm(target["xy"]-tray["xy"])>.015:
        item.update(reject='stack or tray not confirmed')
        return
    item.update(confirmed=True,second=servo.env.steps)
    dest=np.r_[target['xy'],obs.table_z+target['floor']]
    bowls.transfer(servo,bottom,dest,side=-1,yaw=np.pi/2)
    if not servo.done:
        clear()
        if not servo.done:
            save('after_carry',view.overhead(servo.env,obs))
    return True
