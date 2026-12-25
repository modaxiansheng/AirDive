"""Reposition from a verified fragment of the rack before fitting the full face."""
import numpy as np
from depth import cloud,hand,rotation

def suggest(v,report):
    p=cloud(v).reshape(-1,3)
    if not np.isfinite(p).all():return
    x,y,z=p.T
    bands=[]
    for sign in (-1,1):
        mask=(x>.108)&(x<.428)&(sign*y>.182)&(sign*y<.721)&(z>.613)&(z<.692)
        counts,X,Z=np.histogram2d(x[mask],z[mask],bins=(np.arange(.108,.44,.004),np.arange(.61,.705,.004)))
        H=counts.copy();H[:,1:]+=counts[:,:-1];H[1:]+=H[:-1].copy()
        for i,j in zip(*np.where(H>=10)):
            sl=mask&(abs(x-X[i])<.007)&(abs(z-Z[j])<.007)
            if sl.sum()<13 or np.std(z[sl])>.0028 or np.ptp(y[sl])<.071:continue
            # Reject flat cabinet fronts and the continuous worktop.
            sheet=(abs(x-X[i])<.007)&(y>=min(y[sl]))&(y<=max(y[sl]))&(abs(z-Z[j])>.014)&(abs(z-Z[j])<.037)
            if sheet.sum()>.46*sl.sum():continue
            if np.quantile(np.diff(np.sort(y[sl])),.96)>.012:continue
            support=(abs(x-X[i])<.013)&(sign*y>.18)&(sign*y<.73)&(abs(z-Z[j])>.025)&(abs(z-Z[j])<.113)
            if support.sum()<6:continue
            bands.append(dict(sign=sign,d=float(np.median(x[sl])),top=float(np.median(z[sl])),near=float(np.median(y[sl])),n=int(sl.sum()),span=float(np.ptp(y[sl]))))
    if not bands:return
    best=max(bands,key=lambda b:(b['n'],b['span']))
    report['fragment']=best
    if any(b['sign']!=best['sign']and b['n']>=best['n']*.45 for b in bands):return
    dx=best['d']-.411
    dy=best['near']-(.244 if best['sign']>0 else -.115)
    dy=float(np.clip(dy,-.355,.333))
    if not -.307<dx<.018 or abs(dy)<.055:return
    # A retreat and lateral recentering are separate moves. Verify the
    # lateral corridor in a fresh view after the retreat.
    return min(dx,0.),dy
def center(v,send,grab,log,extended=False):
    offset=suggest(v,log)
    if offset is None:return
    dx,dy=offset
    # When the extended drawer is close enough to force a folded elbow,
    # reserve a little extra depth for the vertical descent.
    if extended and log['fragment']['d']<.19 and log['fragment']['span']>.32:
        dx=max(-.305,dx-.043)
        offset=dx,dy
    log['offset']=offset
    ref=rotation(v['quat']);s=v
    p=hand(s)
    if not(.20<p[0]<.284 and abs(p[1])<.047 and 1.20<p[2]<1.36):return
    for leg,dest in [('retreat',np.r_[dx,0.,0.]),('center',np.r_[dx,dy,0.])]:
        if leg=='center':
            w=grab('clear')
            x,y,z=cloud(w).reshape(-1,3).T
            path=(y*np.sign(dy)>.158)&(y*np.sign(dy)<abs(dy)+.21)
            blocked=path&(x<.192)&(x>-.245)&(z>.018)&(z<1.11)
            high=path&(x<.34)&(x>-.050)&(z>=1.11)&(z<1.385)
            log.update(front=int(blocked.sum()),high=int(high.sum()))
            if blocked.any() or high.any():
                # Remain at the retreat point. No sideways translation.
                log['stationary']=True
                return w
        rest=0
        for j in range(54):
            motion=(s['base']-v['base'])@ref;err=dest-motion
            if np.linalg.norm(err)<.006 or rest:rest+=1;speed=np.zeros(2)
            else:speed=err[:2]/max(.044,np.linalg.norm(err)/.534)
            cmd={'action.end_effector_position':np.zeros(3),'action.end_effector_rotation':np.zeros(3),
                 'action.gripper_close':np.ones(1),'action.control_mode':np.ones(1),'action.base_motion':np.r_[speed,0.,0.]}
            done,s=send(cmd,leg)
            change=(s['base']-v['base'])@ref
            log[leg]=dict(n=j+1,change=change)
            if done or not dx-.023<change[0]<.017 or not min(dy,0)-.025<change[1]<max(dy,0)+.025:return
            if np.linalg.norm(ref-rotation(s['quat']))>.042 or abs(change[2])>.013 or np.linalg.norm(hand(s)-p)>.043:return
            if rest>=4:break
        if rest<4 or np.linalg.norm(change-dest)>.015:return
    return grab('centered')

def bracket(v,log):
    """Use two independent views to support a local grip on a partly visible rack."""
    a=log['alignment'];old=a['fragment'];dy=a['retreat']['change']
    y0=.267*old['sign']
    dx=old['d']-dy[0]
    p=cloud(v).reshape(-1,3)
    x,y,z=p.T
    band=(abs(x-dx)<.0095)&(old['sign']*y>.106)&(old['sign']*y<.74)
    top=band&(abs(z-old['top'])<.007)
    target=top&(abs(y-y0)<.034)
    if top.sum()<24 or np.ptp(y[top])<.194 or target.sum()<6:return
    if not np.min(y[target])+.013<y0<np.max(y[target])-.013:return
    if np.std(x[target])>.004 or np.std(z[target])>.003:return
    face=float(np.median(x[top]));height=float(np.median(z[top]))
    support=band&(z<height-.022)&(z>height-.105)
    levels=np.arange(height-.11,height-.015,.004)
    count=np.histogram(z[support],levels)[0]
    present=levels[:-1][count>=3]
    if support.sum()<16 or len(present)<2 or np.ptp(present)<.025:return
    if abs(np.median(x[support])-face)>.007:return
    log.update(face=face,top=height,left=float(np.max(y[top])),right=float(np.min(y[top])),
               inliers=int(top.sum()),support=int(support.sum()),stationary_y=y0)
    return face,height,log['left'],log['right'],log['inliers']
