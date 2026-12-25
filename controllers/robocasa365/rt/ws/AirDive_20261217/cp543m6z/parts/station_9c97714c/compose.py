"""Runs the steps of a sentence one after another with skills that already exist.
Between steps the hand rises, returns to the reset posture, the base returns to the reset place, and new views are taken.
Inputs: instruction, RGB-D with calibration, measured hand, gripper and base. The end of the episode is the only signal the host gives."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import see,arm,pick,plan,water,look,cx_pick
from caps import route
def needs_text(text):return route(text)
def accepts(text):
    r=route(text);return r['level']in('have','here')and all(executable(s)for s in r['steps'])
def executable(s):
    if s['do']=='set':return(s['what'],s['state'])==('faucet','on')
    if s['do']=='act':return s['verb']=='wait for'
    return s['dst']in('plate','bowl','pan','counter','cutting board','sink','under spout')and s['src']in(None,'counter','plate','sink','drawer','toaster')
def order(steps):
    """Water that must run over something is started first. Every other order is the order of the text."""
    out=list(steps)
    for i in range(len(out)-1):
        if out[i]['do']=='move'and out[i]['dst']=='under spout'and out[i+1]=={'do':'set','what':'faucet','state':'on'}:out[i],out[i+1]=out[i+1],out[i]
    return out
class Run:
    def __init__(self,text,v,send,grab,budget,judge=None):
        self.judge=judge
        self.log=[];self.report=dict(text=text,steps=[],log=self.log);self.raw_grab=grab;self.k=0;self.ended=False
        def tee(c,stage):
            done,s=send(c,stage);self.ended|=bool(done);return done,s
        self.tee=tee;self.h=cx_pick.Hand(v,tee,budget,self.log);self.home0=self.h.pose();self.base0=v['base'][:2].astype(float).copy();self.yaw0=self.h.yaw()
        self.outlet=None;self.first=v;self.done=[]
    def grab(self,name,camera=None):
        self.k+=1;return self.raw_grab('s%d_%s'%(self.k,name),camera=camera or('right'if name in('right','right_after')else'left'))
    # hand clear, base back, new views
    def clear(self,tag):
        h=self.h;h.close=0.;p,R=h.pose();z=max(p[2],self.home0[0][2]);n=h.n
        if p[0]>.36 and z-p[2]>.04:       # out from under a tap or shelf before going up
            h.follow(np.r_[max(.30,p[0]-.20),p[1]*.8,p[2]],R,'clear back',tol=.03);p,R=h.pose()
        ok=h.follow(np.r_[p[:2],z],R,'clear up',tol=.03)
        back=see.tob(h.s,np.r_[self.base0,0.])[:2]
        if abs((h.yaw()-self.yaw0+np.pi)%(2*np.pi)-np.pi)>.03:ok&=h.turn(self.yaw0,'turn home');back=see.tob(h.s,np.r_[self.base0,0.])[:2]
        if np.linalg.norm(back)>.015:ok&=h.travel(back,'base home')
        ok&=h.follow(self.home0[0],self.home0[1],'clear home',tol=.015,rot=.08)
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
        if s['item']=='pan'and s['dst']=='sink':return self.pan(s,i)
        h=self.h;leg=dict(item=s['item'],source=s['src'],destination=s['dst'],relation=s['rel'],_done=self.done);hold=0
        t=look.tool(s['item'])
        if t:leg.update(item=t,other='peeler'if t=='knife'else'knife')
        if s['dst']=='under spout':
            leg['destination']='under water';hold=45;w,_=self.flow('flow%s'%i);self.report['water']=None if w is None else {k:(np.round(x,3).tolist()if isinstance(x,np.ndarray)else x)for k,x in w.items()}
            at=w['xy']if w and w['xy']is not None else see.tob(h.s,self.outlet)[:2]if self.outlet is not None else None
            if at is None:return dict(reason='water place unknown',steps=0)
            leg['at']=np.asarray(at,float)
        v=self.grab('left%s'%i)
        if leg['source']is None:
            S=see.Scene();S.raw=[(v,h.q,'left'),(self.grab('right%s'%i,'right'),h.q,'right')];seen={}
            for k in('drawer','counter','sink','plate'):
                if k==s['dst']:continue      # what already lies there is not what is still to come
                n={};x=self.probe(S,dict(leg,source=k),n);seen[k]=n.get('look')
                if x is not None:leg['source']=k;break
            self.report.setdefault('searched',[]).append([leg['item'],seen,leg['source']])
            if leg['source']is None:leg['source']='counter'
        return cx_pick.transfer(leg,h,v,lambda name,camera='left':self.grab(name,camera),self.judge,hold)
    def probe(self,S,leg,n):
        import m_skill,m_see
        T=m_see.Scene()
        for f,q,c in S.raw:T.add(f,q,c)
        leg['pick']=cx_pick.chooser(leg,self.judge);leg['nested']=lambda S,P,C,H,b:pick.nested(S,P,C,H,b,leg['item'])
        try:return m_skill.source(T,leg,None,n)
        except ValueError:return None
    def pan(self,s,i):
        """The vessel skill holds the pan by its handle, carries it level and lets it down into the basin."""
        import k_tip,k_pick,k_see
        h=self.h;v=self.grab('pan%s'%i);log=[];rep=dict(log=log,steps=[]);n=h.n
        def send(c,stage):done,s=self.tee(c,'pan '+stage);h.n+=1;h.s={k:s[k]for k in h.s};return done,s
        def g(name,camera='left'):return self.grab('p_'+name,camera)
        k=k_pick.Hand(v,send,h.budget-h.n,log);why=None;at=None
        try:
            st=k_tip.hold_pan(k,v,g,rep,False);S=st['S'];S.rebase(k.s);b=k_tip.basin_spots(S,st['o'],st['b'],rep)
            if not b:raise pick.Stop('no basin')
            st['basin_world']=rep.pop('basin_world')
            w=[(k_see.tow(k.s,np.r_[x,0.])[:2],z)for x,z in b];k_tip.level_disc(k,st,None,rep,w,'sink');k_tip.vessel.let_go(k,st['g']);why='placed';at=w[0][0]
        except pick.Stop as e:why='pan: '+str(e)
        h.q=arm.solve(arm.START,*h.pose(rel=True),n=200,pull=.02)[0];h.trail=[];h.mark();pics=None
        if why!='placed':T=cx_pick.see.Scene();T.add(self.grab('pl%s'%i,'left'),h.q,'left').add(self.grab('pr%s'%i,'right'),h.q,'right');pics=cx_pick.snap(T)
        return dict(reason=why,pictures=pics,steps=h.n-n,at_last=at if at is not None else h.s['hand'][:2],tries=[{a:x for a,x in rep.items()if a not in('log','steps','basin_world')}])
def overhang(f,level):
    """Front end of whatever stands high over the basin. Used when the tap skill's own outlet estimate is empty."""
    if level is None:return None
    p=see.cloud(f).reshape(-1,3);k=(p[:,0]>.34)&(p[:,0]<.85)&(abs(p[:,1])<.30)&(p[:,2]>level+.10)&(p[:,2]<level+.42);p=p[k]
    if len(p)<30:return None
    front=np.quantile(p[:,0],.03);q=p[p[:,0]<front+.03];return np.r_[np.median(q[:,0]),np.median(q[:,1]),q[:,2].min()]if np.ptp(q[:,1])<.10 else None
def run(text,v,send,grab,budget,judge=None):
    r=route(text)
    import part
    if not part.accepts(text):return dict(text=text,reason='not routed',needs=r['needs'],steps=[],log=[])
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
                    if good:q.done.append((o['at_last'],.06))
                o.pop('log',None);o.get('leg',{}).pop('_done',None);rep['steps'].append(dict(step=s,attempt=attempt,good=bool(good),result=o))
                if good:break
            if not good:raise pick.Stop('step %d failed: %s'%(i+1,o['reason']))
        for _ in range(12):q.h.tick(np.zeros(3),np.zeros(3),'settle')
        rep['reason']='all steps done without native end'
    except pick.Stop as e:rep['reason']=str(e)
    except pick.Done:rep['reason']='native end'
    rep['used']=q.h.n;return rep
