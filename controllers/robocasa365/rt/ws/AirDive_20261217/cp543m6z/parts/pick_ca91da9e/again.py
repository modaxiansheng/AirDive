"""casa_v8/atomic: a skill that stops by its own checks with steps left is asked again from a place a few centimetres beside the first one.
Inputs: the skill's own report that it stopped, the measured hand and base pose. The hand goes home on the way it came, then only the base moves."""
import numpy as np
import arm,see
import goback as hand
SIDE=((0.,.08),(0.,-.08),(-.07,0.),(-.07,.08),(-.07,-.08))      # metres from the first place, x forward, y left
def run(skill,text,v,send,grab,budget,least=60):
    log=[];n=[0];h=hand.Hand(v,None,10**6,log);p0,R0=h.pose();b0=np.array(v['base'][:2],float);M=see.yawmat(v['quat'])[:2,:2];tries=[];r={};end=[False]
    def tell(cmd,stage):
        done,s=send(cmd,stage);n[0]+=1;end[0]=bool(done);h.s={k:s[k]for k in h.s};h.q=arm.solve(h.q,*h.pose(rel=True),n=5)[0];h.mark();return done,s
    def count(cmd,stage):n[0]+=1;done,s=send(cmd,stage);end[0]=bool(done);return done,s
    h.send=count
    for k in range(len(SIDE)+1):
        if k:
            try:
                h.grip(False,8,'open')
                if np.linalg.norm((h.s['base'][:2]-b0)@M)<.15:h.home()
                h.drive(np.asarray(SIDE[k-1])-(h.s['base'][:2]-b0)@M,'other place')
                h.follow(p0,R0,'start posture',tol=.010,rot=.05,slack=20);h.settle(p0,R0,'start posture')
            except hand.Done:break
            if end[0]or budget-n[0]<least:break
            v=grab('left_again%d'%k,camera='left')
        r=skill(text,v,tell,(lambda name,camera='left',k=k:grab(name if not k else'%s_again%d'%(name,k),camera=camera)),budget-n[0])
        tries.append(dict(k=k,reason=r.get('reason'),steps=n[0]))
        if end[0]or budget-n[0]<least:break
    return dict(r,tries=tries,moves=log,steps=n[0])
