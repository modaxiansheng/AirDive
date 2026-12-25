"""One sentence, one skill, one hand: carry a kettle to a free burner and turn that burner on. Pan sentences go to tip.py.
Inputs: instruction, RGB-D of the robot's cameras, calibration, proprioception. Planning is limited by counted checks, never by a clock."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan,pick,vessel,knob,tip
from pick import Stop,Done
def kettle(text):
    s=vessel.steps(text)
    if not s or not vessel.accepts(text):return None
    if len(s)==1:return'carry'
    return'boil'if len(s)==2 and s[1]['do']=='set'and s[1]['what']in('burner','stove')and s[1]['state']=='on'else None
def accepts(text):return kettle(text)is not None or tip.accepts(text)
def ready(h,S,rep):
    """Back to the posture of the start, where the arm hides little and all routes begin. The way is straight in the joints, so no joint can meet its stop
    and a wrist that was wound up while carrying unwinds. If something is near, the base first steps back from the counter."""
    note=rep.setdefault('ready',[])
    for back in(0.,-.16,-.12):
        if back:h.drive(np.array([back,0.]),'step back')
        S.rebase(h.s);r=plan.Router(S.points()[0],h.s['base'][2],h.q);q0=h.q.copy();n=max(2,int(np.ceil(np.abs(arm.START-q0).max()/.22)));W=[];hit=None
        for up in(0.,.10):      # straight, or first a little up
            W=[];hit=None;q1=q0
            if up:
                p,A=h.pose(rel=True);q1,e,w,l=arm.solve(q0,p+[-.04,0,up],A,n=80)
                if e>.01 or q1[3]>plan.STRETCH:continue
                W.append(q1)
            for k in range(1,n+1):
                q=q1+(arm.START-q1)*k/n;p,A=arm.chain(q)[:2];p=p+[0,0,r.z0]
                if plan.body(r.P,q,r.z0)>2 or sum(plan.touching(r.P,p,A,plan.OPEN,.004,.004))>2:hit=round(k/n,2);break
                W.append(q)
            if hit is None:break
        note.append([back,hit])
        if hit is None:
            for i,q in enumerate(W):
                p,A=arm.chain(q)[:2];h.follow(p+[0,0,h.s['base'][2]],A,'ready',tol=.05 if i<len(W)-1 else .025,rot=.3 if i<len(W)-1 else .12,cap=.045,slack=8)
            h.settle();return True
    return False
def run(text,first,send,grab,budget,judge=None):
    k=kettle(text)
    if k is None:return tip.run(text,first,send,grab,budget,judge)if tip.accepts(text)else dict(reason='unsupported instruction')
    log=[];rep=dict(text=text,kind=k,log=log);n=[0];h=pick.Hand(first,send,budget,log);start={a:np.array(first[a])for a in('base','quat')}
    def g(name,camera='left'):n[0]+=1;return grab('s%d_%s'%(n[0],name),camera=camera)
    try:
        vessel.kettle_to_burner(h,first,g,judge,rep);rep['carried']=h.n;S=see.Scene();pick.seen(S,h,g,'after')
        if k=='boil':
            ready(h,S,rep)
            for t in range(2):
                rep['knob%d'%t]=q=knob.turn_on_near(rep['burner_world'],g('panel%d'%t),g,h,start,text,rep.get('rows')or(),rep.get('spots_world')or(),(rep,'knob%d'%t))
                if q['reason']not in('no knobs seen','tries used')or h.n>budget-150:break
                h.drive(np.array([-.18,0.]),'step back')          # a wider view of the panel
            rep['reason']=q['reason'];b=np.array(rep['burner_world'],float);rep['away']=vessel.away(h,[b,b+[0,0,.10],b+[0,0,.20]])
        else:rep['reason']='vessel set down'
    except Stop as e:rep['reason']='stopped: '+str(e)
    except Done:rep['reason']='native end'
    try:g('end','left');g('end','right')
    except Exception:pass
    rep['used']=h.n;rep.pop('rows',None);return rep
