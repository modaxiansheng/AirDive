"""Runs the steps of a sentence one after another with skills that already exist.
Between steps the hand rises, returns to the reset posture, the base returns to the reset place, and new views are taken.
Inputs: instruction, RGB-D with calibration, measured hand, gripper and base. The end of the episode is the only signal the host gives."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import see,arm,pick,plan,water,look,enclose,far
from caps import route
def needs_text(text):return route(text)
def accepts(text):
    r=route(text);return r['level']in('have','here')and all(executable(s)for s in r['steps'])
def executable(s):
    if s['do']=='set':return(s['what'],s['state'])==('faucet','on')
    if s['do']=='act':return s['verb']=='wait for'
    if s['src']in enclose.CLOSED or s['dst'].split()[-1]in enclose.CLOSED:return True
    return s['dst']in('plate','bowl','pan','counter','cutting board','sink','under spout')and s['src']in(None,'counter','plate','sink','drawer','toaster')
def order(steps):
    """Water that must run over something is started first. Every other order is the order of the text."""
    out=list(steps)
    for i in range(len(out)-1):
        if out[i]['do']=='move'and out[i]['dst']=='under spout'and out[i+1]=={'do':'set','what':'faucet','state':'on'}:out[i],out[i+1]=out[i+1],out[i]
    return out
class Run:
    def __init__(self,text,v,send,grab,budget,judge=None):
        self.judge=enclose.Few(judge)if judge else None;self.shelf=False;self.done_in=[]
        self.log=[];self.report=dict(text=text,steps=[],log=self.log);self.raw_grab=grab;self.k=0;self.ended=False
        def tee(c,stage):
            done,s=send(c,stage);self.ended|=bool(done);return done,s
        self.tee=tee;self.h=pick.Hand(v,tee,budget,self.log);self.home0=self.h.pose();self.base0=v['base'][:2].astype(float).copy();self.yaw0=self.h.yaw()
        self.outlet=None;self.first=v;self.done=[]
    def grab(self,name,camera=None):
        if name.startswith('dbg'):
            if self.k>=60:return None
            camera='wrist'
        if self.k>=97:raise pick.Stop('view budget')
        self.k+=1;return self.raw_grab('s%d_%s'%(self.k,name),camera=camera or('right'if name in('right','right_after')else'left'))
    # hand clear, base back, new views
    def clear(self,tag):
        h=self.h;h.close=0.;n=h.n;a=h.log[-1]if h.log else{}
        if h.up():
            if self.shelf:h.drive(np.array([-.22,0.]),'clear base')
            h.rise(h.z_low,'torso down')
        if self.shelf and a.get('result')=='stall'and a['error_mm']>30:enclose.untangle(h)
        if getattr(h,'trail',None):h.follow(self.home0[0],self.home0[1],'clear in',tol=.04,rot=.15);far.homeward(h)
        p,R=h.pose();z=max(p[2],self.home0[0][2])
        if p[0]>.36 and z-p[2]>.04:       # out from under a tap or shelf before going up
            h.follow(np.r_[max(.30,p[0]-.20),p[1]*.8,p[2]],R,'clear back',tol=.03);p,R=h.pose()
        ok=h.follow(np.r_[p[:2],z],R,'clear up',tol=.03)
        if self.shelf:ok&=h.follow(self.home0[0],self.home0[1],'clear in',tol=.03,rot=.12)      # hand home before the base goes forward under a shelf
        back=see.tob(h.s,np.r_[self.base0,0.])[:2]
        if abs((h.yaw()-self.yaw0+np.pi)%(2*np.pi)-np.pi)>.03:ok&=h.turn(self.yaw0,'turn home');back=see.tob(h.s,np.r_[self.base0,0.])[:2]
        if np.linalg.norm(back)>.015:ok&=(enclose.slide if self.shelf else h.travel)(*((h,back,'base home')if self.shelf else(back,'base home')))
        good=h.follow(self.home0[0],self.home0[1],'clear home',tol=.015,rot=.08)
        if not good and np.linalg.norm(h.pose()[0]-self.home0[0])>.04:
            enclose.untangle(h);h.drive(see.tob(h.s,np.r_[self.base0,0.])[:2],'base home');good=h.follow(self.home0[0],self.home0[1],'clear home',tol=.015,rot=.08)
        ok&=good
        for _ in range(2):h.tick(np.zeros(3),np.zeros(3),'still')
        e=h.pose()[0]-self.home0[0];self.report['steps'].append(dict(step='clear '+tag,ok=bool(ok),error_mm=round(1000*float(np.linalg.norm(e)),1),steps=h.n-n));return ok
    def faucet(self):
        """The frozen tap skill of pilot7. Its result is then checked in the picture: running water is a thin blue streak."""
        import operate_faucet
        h=self.h;v=self.grab('tap');frames={}
        def send(c,stage):
            if h.n>=h.budget:raise pick.Stop('budget')
            done,s=self.tee(c,'tap '+stage);h.n+=1;h.s={k:s[k]for k in h.s};h.q=arm.solve(h.q,*h.pose(rel=True),n=5)[0]
            if done:raise pick.Done('native end')
            return done,s
        def grab(name):frames[name]=self.grab(name);return frames[name]
        n=h.n;o=operate_faucet.run('turn on the sink faucet',v,send,grab,h.budget-h.n)
        f=frames.get('panel');tip=None
        if f is not None:
            import spout
            try:
                t=spout.estimate(f,dict(o))
                if t is not None:tip=np.r_[t[0]-t[3],t[1],t[2]]
            except Exception as e:o['tip_error']=repr(e)
            tip=tip if tip is not None else overhang(f,o.get('surface'))
            if tip is not None:self.outlet=see.tow(f,tip)
        return dict(reason=o.get('reason'),steps=h.n-n,tip=tip,detail={k:o[k]for k in('surface','pairs','slot','first_rejection','basin','upright','blocked','above_count','obstacles')if k in o})
    def flow(self,tag):
        views=[self.grab(tag+'_l','left'),self.grab(tag+'_r','right')];o=None if self.outlet is None else see.tob(views[-1],self.outlet);return water.stream(views,o),views
    def move(self,s,i):
        h=self.h;leg=dict(item=s['item'],source=s['src'],destination=s['dst'],relation=s['rel'],_done=self.done,rank=s.get('rank'),holds=s.get('holds'));hold=0
        t=look.tool(s['item'])
        if t:leg.update(item=t,other='peeler'if t=='knife'else'knife')
        if s['dst']=='under spout':
            leg['destination']='under water';hold=45;w,_=self.flow('flow%s'%i);self.report['water']=None if w is None else {k:(np.round(x,3).tolist()if isinstance(x,np.ndarray)else x)for k,x in w.items()}
            at=w['xy']if w and w['xy']is not None else see.tob(h.s,self.outlet)[:2]if self.outlet is not None else None
            if at is None:return dict(reason='water place unknown',steps=0)
            leg['at']=np.asarray(at,float)
        v=self.grab('left%s'%i)
        if leg['source']in enclose.CLOSED or leg['destination'].split()[-1]in enclose.CLOSED:
            leg['source']=leg['source']or'counter';leg['_done_in']=self.done_in;self.shelf=True;return enclose.transfer(leg,h,v,lambda name,camera='left':self.grab(name,camera),self.judge)
        if leg['source']is None:leg['any']=('drawer','counter')if t else('drawer','counter','sink','plate');leg['source']=leg['any'][0]
        if hold or leg.get('any')or leg['destination']in enclose.CLOSED:return pick.transfer(leg,h,v,lambda name,camera='left':self.grab(name,camera),self.judge,hold)
        # A plain step: the grasps of pick M. Same episode, same step counter.
        import cx_pick
        n=h.n;log=[]
        def send(c,stage):done,s=self.tee(c,stage);h.n+=1;h.s={k:s[k]for k in h.s};return done,s
        k=cx_pick.Hand(v,send,h.budget-h.n,log);k.home0=np.array(h.home,float)
        try:o=cx_pick.transfer(leg,k,v,lambda name,camera='left':self.grab(name,camera),self.judge,0,lambda S,c,note:pick.choose(S,c,leg['item'],self.judge,note))
        finally:h.q=arm.solve(arm.START,*h.pose(rel=True),n=200,pull=.02)[0];h.close=k.close
        return dict(o,steps=h.n-n)
def overhang(f,level):
    """Front end of whatever stands high over the basin. Used when the tap skill's own outlet estimate is empty."""
    if level is None:return None
    p=see.cloud(f).reshape(-1,3);k=(p[:,0]>.34)&(p[:,0]<.85)&(abs(p[:,1])<.30)&(p[:,2]>level+.10)&(p[:,2]<level+.42);p=p[k]
    if len(p)<30:return None
    front=np.quantile(p[:,0],.03);q=p[p[:,0]<front+.03];return np.r_[np.median(q[:,0]),np.median(q[:,1]),q[:,2].min()]if np.ptp(q[:,1])<.10 else None
def run(text,v,send,grab,budget,judge=None):
    r=route(text)
    if not accepts(text):return dict(text=text,reason='not routed',needs=r['needs'],steps=[],log=[])
    q=Run(text,v,send,grab,budget,judge);todo=order(r['steps']);rep=q.report;rep['plan']=todo
    try:
        for i,s in enumerate(todo):
            for attempt in(0,1):
                if s['do']=='set':
                    o=q.faucet();q.clear('after tap');w,_=q.flow('check%d%d'%(i,attempt));good=w is not None or o['reason']=='no native completion';o['water_seen']=None if w is None else w['how']
                elif s['do']=='act':
                    for _ in range(60):q.h.tick(np.zeros(3),np.zeros(3),'wait')
                    o,good=dict(reason='waited'),True
                else:
                    o=q.move(s,'%d%d'%(i,attempt));good=o['reason']=='placed'
                    q.clear('after move')
                    if good and o['leg'].get('_mate')is not None:q.done_in.append((o['leg']['_mate'],.06))
                    if good:(q.done_in if s['dst'].split()[-1]in enclose.CLOSED else q.done).append((o['at_last'],.06))
                o.pop('log',None);[o.get('leg',{}).pop(k,None)for k in('_done','_mate','_like','_far','_want')];o.get('leg',{}).pop('_done_in',None);rep['steps'].append(dict(step=s,attempt=attempt,good=bool(good),result=o))
                if good:break
            if not good:raise pick.Stop('step %d failed: %s'%(i+1,o['reason']))
        for _ in range(12):q.h.tick(np.zeros(3),np.zeros(3),'settle')
        rep['reason']='all steps done without native end'
    except pick.Stop as e:rep['reason']=str(e)
    except pick.Done:rep['reason']='native end';rep['last']={k:v for k,v in getattr(q.h,'current',{}).items()if k in('tries','stage')}
    rep['used']=q.h.n;rep['asked']=q.judge.used if q.judge else 0;return rep
