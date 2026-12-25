"""Look for the two horizontal leading edges of a lowered countertop oven."""
import numpy as np
from depth import cloud,hand,rotation
norm=np.linalg.norm
def profile(v,log):
    p=cloud(v)
    if not np.isfinite(p).all():return
    x,y,z=p.transpose(2,0,1)
    sel=(x>.13)&(x<.72)&(abs(y)<.48)&(z>.858)&(z<.99)
    hist,g=np.histogram(z[sel],np.arange(.856,.985,.002))
    if hist.max()<400:return
    flat=sel&(abs(z-(g[hist.argmax()]+.001))<.002)
    if np.ptp(y[flat])<.37 or np.ptp(x[flat])<.079:return
    table=float(np.median(z[flat]))
    band=(x>.105)&(x<.62)&(abs(y)<.399)&(z>table+.042)&(z<table+.096)
    if band.sum()<160:return
    near=float(np.percentile(x[band],.03))
    first=band&(abs(x-near)<.038)
    if first.sum()<65:return
    ymin,ymax=np.quantile(y[first],[.008,.992])
    zmid=np.median(z[first]);mid=.5*(ymin+ymax)
    log.update(table=table,front=near,edge_z=zmid,y=[ymin,ymax],points=int(first.sum()))
    if not (.206<ymax-ymin<.44 and abs(mid)<.245 and .050<zmid-table<.09):return
    rail=(abs(x-near)<.033)&(abs(y-mid)<.115)&(z>table+.009)&(z<zmid-.022)
    if rail.sum()<12 or np.ptp(y[rail])<.108:
        # No handle bar in front: the door is a plain plate and the space under its front edge is open. The finger then goes
        # just below the measured lower rim of the plate instead of between plate and bar.
        rim=(abs(x-near)<.010)&(abs(y-mid)<.115)&(z>table+.03)&(z<zmid+.02)
        if rim.sum()<30 or np.ptp(y[rim])<.15:return
        bottom=float(np.quantile(z[rim],.03));gap=(abs(y-mid)<.115)&(x>near-.03)&(x<near+.05)&(z>table+.008)&(z<bottom-.006)
        log.update(rim_bottom=bottom,under=int(gap.sum()))
        if gap.sum()>6 or bottom-table<.034:return
        low=2*(bottom-.0165)-zmid+.006;log.update(bar_z=float(low),bar_x=near,bar_pixels=0,plain=True)
    else:
        # A post that carries the bar reaches higher than the bar itself. Take the usual height over the width.
        yy,zz=y[rail],z[rail];cut=np.linspace(yy.min(),yy.max()+1e-6,9);tops=[np.quantile(zz[(yy>=a)&(yy<b)],.95)for a,b in zip(cut,cut[1:])if((yy>=a)&(yy<b)).sum()>1]
        low=float(min(np.quantile(zz,.97),np.median(tops)+.001))if len(tops)>4 else float(np.quantile(zz,.97))
        log.update(bar_z=low,bar_x=float(np.quantile(x[rail],.02)),bar_pixels=int(rail.sum()))
        if not (.023<zmid-low<.062):return
    # A second stationary appliance face behind the opening must be visible.
    # A tall oven shows only the strip above its opening, higher than the usual window.
    for up,tall,wide in((.255,.105,0.),(.36,.055,.25)):
        panel=(x>near+.15)&(x<near+.33)&(abs(y-mid)<.245)&(z>zmid+.008)&(z<zmid+up)
        if panel.sum()<110:continue
        hist,g=np.histogram(x[panel],np.arange(near+.15,near+.33,.004))
        wall=panel&(abs(x-(g[hist.argmax()]+.002))<.005)
        log.update(upright=int(wall.sum()))
        if wall.sum()>=72 and np.ptp(z[wall])>=tall and np.ptp(y[wall])>=wide:break
    else:return
    log['body']=float(np.median(x[wall]))
    return np.r_[near,mid,zmid]

def run(instruction,v,send,grab,budget):
    if instruction.casefold().strip(' .')!='close the toaster oven door':return dict(reason='instruction')
    r={'initial':{}}
    pos=profile(v,r['initial'])
    if pos is None:return dict(r,reason='no upper and lower edge')
    x,y,z=cloud(v).transpose(2,0,1)
    guard=(x>-.38)&(x<.0)&(z>.63)&(z<1.11)&(abs(y)<.415)&((x>.073)|(abs(y)>.149))
    r['blocked']=int(guard.sum())
    ref=rotation(v['quat']);p=hand(v);mid=float(np.mean(r['initial']['y']));half=np.ptp(r['initial']['y'])*.5
    side=abs(mid+(half-.085)*(1 if mid>=0 else -1))
    # A slot in front of the shoulder folds the arm. Stand further back there instead of refusing.
    stand=.408 if side>.20 else float(np.clip(pos[0]+.329,.408,.470));r['stand']=stand;dx=pos[0]-stand
    if not (-.33<dx<-.05 and .183<p[0]<.27 and abs(p[1])<.061 and 1.22<p[2]<1.361) or guard.any():
        return dict(r,reason='insufficient room')
    s=v;stopped=0
    for j in range(66):
        drift=(s['base']-v['base'])@ref;err=dx-drift[0]
        if stopped or abs(err)<.004:spd=0.;stopped+=1
        else:spd=float(np.clip(err/.047,-.55,.12))
        done,s=send({'action.end_effector_position':np.zeros(3),'action.end_effector_rotation':np.zeros(3),
                     'action.gripper_close':np.ones(1),'action.control_mode':np.ones(1),
                     'action.base_motion':np.r_[spd,0.,0.,0.]},'retreat')
        shift=(s['base']-v['base'])@ref;r['shift']=shift
        if done:return dict(r,reason='native end')
        if (abs(shift[1])>.019 or not dx-.024<shift[0]<.018 or norm(ref-rotation(s['quat']))>.046
            or norm(hand(s)-p)>.048):return dict(r,reason='stance deviation')
        if stopped>=4:break
    if stopped<4 or abs(shift[0]-dx)>.013:return dict(r,reason='no settle')
    w=grab('front')
    log=r['repeat']={};check=profile(w,log)
    if check is None:return dict(r,reason='repeat inconclusive')
    delta=check@rotation(w['quat']).T@ref+shift-pos
    # The arm can hide one end of the door in one of the two views. One end that did not move is enough.
    ends=np.asarray(log['y'])+shift[1]-np.asarray(r['initial']['y']);delta[1]=ends[abs(ends).argmin()];r['ends']=ends
    r['residual']=delta
    if np.any(abs(delta)>[.012,.018,.012]):return dict(r,reason='unstable fit')
    import hook
    return hook.raise_lip(w,send,grab,r)
