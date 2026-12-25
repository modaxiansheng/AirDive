"""One transfer of a longer sentence. What to take and where to put it comes from the sentence; the grasp, the route and the hold are those of pick M
(m_skill), the places it does not know (board, basin, running water) come from the older step executor (pick). A pair that cannot be planned as one
motion is picked, carried in, seen again and placed. Inputs: instruction, RGB-D with calibration, measured hand, gripper and base."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
import pick as O,look as looks,names
import m_skill as M,m_see as see,m_plan as plan
from pick import Stop,Done
class Hand(M.Hand):
    def __init__(self,v,send,budget,log):
        super().__init__(v,send,budget,log);self.home0=np.array(v['base'][:2],float)
    def settle(self,*a):return M.Hand.settle(self,*a)if a else O.Hand.settle(self)
    turn=O.Hand.turn;yaw=O.Hand.yaw;travel=O.Hand.travel
def crop(S,c,pad=1.6,least=60):
    """The picture of a candidate in the view that holds most of it."""
    best=None
    for w in S.views:
        if w['name'].startswith('wrist')or w.get('rgb')is None:continue
        p=(see.tow(S.ref,c['pts'])-w['T'][:3,3])@w['T'][:3,:3];p=p[p[:,2]>.05]
        if len(p)<5:continue
        uv=p@w['K'].T;uv=uv[:,:2]/uv[:,2:];h,b=w['rgb'].shape[:2];k=((uv>0)&(uv<[b,h])).all(1);n=k.mean()*np.ptp(uv,axis=0).max()
        if k.mean()>.7 and(best is None or n>best[0]):best=(n,w,uv[k])
    return None if best is None else names.crop(best[1]['rgb'],best[2],224,pad,least)
def tones(pts,P,C):
    """Largest step of colour along the long axis of a thing, each side at least a fifth of it."""
    p=np.unique(np.round(pts,4),axis=0);k=(abs(P[:,:2]-np.median(p,0)[:2])<.25).all(1)
    if not k.any():return 0
    d,n=cKDTree(P[k]).query(p);c=C[k][n].astype(float)[d<.006];p=p[d<.006]
    if len(p)<16:return 0
    q=p[:,:2]-p[:,:2].mean(0);t=q@np.linalg.svd(q,full_matrices=False)[2][0];best=0.
    for f in np.arange(.2,.81,.05):
        s=np.quantile(t,f)
        if(t>s).any():best=max(best,float(np.linalg.norm(np.median(c[t<=s],0)-np.median(c[t>s],0))))
    return round(best)
def flat(name):return bool({'sponge','cloth','towel'}&set(name.split()))
def x_near(x):p=np.median(x['pts'],0);return abs(p[1])<.95 and p[0]>.12
def chooser(leg,judge,named=None):
    """Which of the measured candidates the noun means: length for two tools, usual colour, then the frozen name judge, then nearness."""
    def pickone(S,c,note):
        P=S.points()[0]
        for a,r in leg.get('_done',[]):a=see.tob(S.ref,np.r_[a,0.])[:2];c=[x for x in c if np.linalg.norm(np.median(x['pts'],0)[:2]-a)>r]
        if leg['destination']=='cutting board'and c:
            b=note['counter'];H,U,_=S.bev(b+.40)
            for d in O.boards(H,U,b):c=[x for x in c if np.linalg.norm(np.median(x['pts'],0)[:2]-d['mid'])>.55*np.sqrt(d['area'])]
        C=S.points()[1]
        for x in c:x['rgb']=C[x.get('own',~x['keep'])]
        note['free_sources']=len(c)
        if not c:return None
        if leg.get('other'):
            # Part of a tool in a drawer is out of sight, so its length and width say little. A knife is a blade and a handle of two colours, a peeler is of one.
            if leg['source']=='drawer':
                k=sorted([x for x in c if looks.extent(x['pts'])[0]>.04 and x_near(x)],key=lambda x:-x['area'])[:2];s=[tones(x['pts'],P,C)for x in k];note['tones']=s
                if len(k)==2:
                    i=int(s[1]>s[0]);
                    if s[i]>=35 and s[i]>1.25*s[1-i]or s[i]>=15 and s[1-i]<=5:return k[i if leg['item']=='knife'else 1-i]
                elif len(k)==1 and s[0]>=100:return k[0]if leg['item']=='knife'else None
            x=looks.pair(c,leg['item'],leg['other'],note)
            if x is not None:return x
            c=[x for x in c if looks.extent(x['pts'])[0]>.06 and looks.extent(x['pts'])[0]/max(looks.extent(x['pts'])[1],.01)>1.4]
            if judge is None or not c:return None
            s=[]
            for x in c:
                im=crop(S,x);q=None if im is None else judge(im,[leg['item'],leg['other']],'choose');s.append(-9. if q is None else q[0]-q[1])
            note['tool_judge']=np.round(s,2).tolist();i=int(np.argmax(s));return c[i]if s[i]>.3 or len(c)==1 and s[i]>-.3 else None
        if len(c)==1 and leg['source']!='counter':return c[0]      # the only thing at a named place
        x=looks.choose(c,leg['item'],note)
        if x is not None:return x
        if flat(leg['item']):
            # A sponge or a cloth: the only loose thing that lies flat on the worktop and fits the hand. The name judge does not know it when it sees it from here.
            b=note.get('counter');k=[]
            for x in c:
                e=looks.extent(x['pts']);t=float(np.quantile(x['pts'][:,2],.95))
                if b is not None and .012<t-b<.055 and .05<e[0]<.17 and .035<e[1]<.13 and x_near(x):k.append(x)
            note['flat']=len(k)
            if len(k)==1:return k[0]
        near=lambda x:float(np.linalg.norm(np.median(x['pts'],0)[:2]-[.45,0.]))
        if named is not None:return named(S,c,note)
        if judge is not None:
            c=sorted([x for x in c if near(x)<1.0],key=near)[:6]
            from PIL import Image
            s=[]
            for x in c:im=crop(S,x);s.append(-9. if im is None else float(judge(im,[names.noun(leg['item'])],'score')[0]))
            if not s:return None
            note['judge']=np.round(s,2).tolist();i=int(np.argmax(s));t=sorted(s)[::-1]
            if s[i]>0. and(len(s)==1 or t[0]-t[1]>.5):return c[i]
            return c[i]if note.get('last_look')and s[i]>-2. else None
        c=sorted(c,key=near);return c[0]if len(c)==1 or near(c[1])-near(c[0])>.20 else None
    return pickone
def snap(S,cap=6):
    """Small copies of the pictures at hand, for the record of a lost step only. Nothing reads them during the episode."""
    import base64,io
    from PIL import Image
    out=[]
    for w in S.views[-cap:]:b=io.BytesIO();Image.fromarray(w['rgb']).resize((224,224)).save(b,'JPEG',quality=70);out.append([w['name'],base64.b64encode(b.getvalue()).decode()])
    return out
def survey(S,h,grab,k,note,leg):return O.survey(S,h,grab,k,note,leg)
def transfer(leg,h,v,grab,judge=None,hold_steps=0,named=None):
    log=h.log;r=dict(leg=leg,log=log,tries=[],stage='parse');begin=h.n;leg['pick']=chooser(leg,judge,named);leg['nested']=lambda S,P,C,H,b:O.nested(S,P,C,H,b,leg['item'])
    if'at'in leg:leg['at_world']=see.tow(v,np.r_[leg['at'],0.])[:2]
    old=leg['destination']in('cutting board','sink','under water')
    def find(S,note,src=None):
        S.rebase(h.s)
        if'at'in leg:leg['at']=see.tob(h.s,np.r_[leg['at_world'],0.])[:2]
        a=M.source(S,leg,None,note)if src is None else src
        return a,(O if old else M).destination(S,leg,None,note,a)
    looked=0
    def again(S,note):
        nonlocal looked
        while looked<5:
            looked+=1
            if survey(S,h,grab,looked-1,note,leg):return True
        return False
    def fresh(tag):
        S=see.Scene()
        for c,f in M.look(grab,tag):S.add(f,h.q,c)
        return S
    rejected=[];lost=[]
    try:
        S=see.Scene();S.add(v,h.q,'left')
        for c,f in M.look(grab,'start',('right',)):S.add(f,h.q,c)
        for attempt in range(9):
            note=dict(rejected=[list(x)for x in rejected],lost=list(lost),last_look=looked>=4);r['tries'].append(note);src,dst=find(S,note)
            if leg['source']=='drawer'and note.get('front',1.)<.27 and not r.get('stood_back'):
                r['stood_back']=1;h.drive((-min(.20,.33-note['front']),0.))
                for c,f in M.look(grab,'back%d'%attempt):S.add(f,h.q,c)
                src,dst=find(S,note)
            if src is None or(dst is None and looked<5):
                if not again(S,note):r['pictures']=snap(S);raise Stop('no unique source')
                continue
            if r.get('grabs',0)>=4:raise Stop('attempts used')
            if dst is None:r['pictures']=snap(S);raise Stop('no unique destination')
            O.Hand.settle(h);p,R=h.pose();P=S.points()[0];z0=h.s['base'][2];h.close=0.;best=None
            hard=dict(centre=r.get('hard',0)>0,flip=r.get('hard',0)%2==1)
            joint=not dst.get('under')and np.linalg.norm(np.median(src['pts'],0)[:2]-dst['center'])<.95 and r.get('hard',0)<2
            if joint:best=M.options(src,P,dst,h.q,p,R,z0,note,**hard)
            if best is None:note['mode']='pick, carry, place';best=M.options(src,P,None,h.q,p,R,z0,note)
            if best is None:
                if not r.get('replanned'):r['replanned']=1;h.home('neutral');lost=[];S=fresh('neutral%d'%attempt);continue
                if not again(S,note):raise Stop('no reachable clear route')
                continue
            g=best['g'];note.update(off=best['off'],grasp=dict(p=g['p'].tolist(),width=g['width'],under=g['under'],yaw=g['yaw'],tilt=g['tilt']),limit=best['way']['limit'])
            for k in(0,1,2):
                if best is None or np.hypot(*best['off'])<=.01:break
                if k==2:best=None;break
                note.setdefault('drove',[]).append(h.drive(best['off']))
                for c,f in M.look(grab,'moved%d_%d'%(attempt,k)):S.add(f,h.q,c)
                was=best['place'];src2,dst2=find(S,note);best=None
                if src2 is None or was and dst2 is None:break
                src,dst=src2,dst2;p,R=h.pose();P=S.points()[0];to=dst if was else None
                best=M.options(src,P,to,h.q,p,R,z0,note,stay=True,flip=hard['flip'])or(M.options(src,P,to,h.q,p,R,z0,note)if k<1 else None)
            if best is None:
                r['missed']=r.get('missed',0)+1
                if r['missed']>2:raise Stop('no route after base shift')
                continue
            g=best['g'];r['stage']='pick';ok=True;W=best['way']['way'];seen_as=None
            for i,(a,A)in enumerate(W):
                last=i==len(W)-1
                if last:
                    if leg.get('other')is None:seen_as=M.closeup(grab,src,leg,judge,note,'close%d'%attempt)
                    if seen_as is False and(len(note['sources'])<2 or r.get('vetoes',0)>=2):seen_as=None
                    if seen_as is False:break
                ok=h.follow(a,A,'descend'if last else'approach',tol=.005 if last else .012,cap=.022 if last else .035)
                if not ok and not last:break
            rel=(g['p']-np.median(src['pts'],0)).tolist()
            if not last:
                if r.setdefault('stalled',0)>=2:raise Stop('approach stalled')
                r['stalled']+=1;note['failed']='approach stalled';lost.append((rel,g['yaw']));p,R=h.pose();h.follow(np.r_[max(.30,p[0]-.10),p[1],max(p[2],best['way']['z'])],R,'back',tol=.02);S=fresh('stall%d'%attempt);continue
            if seen_as is False:
                r['vetoes']=r.get('vetoes',0)+1;rejected.append(see.tow(S.ref,np.median(src['pts'],0)).tolist());p,R=h.pose();h.follow(np.r_[p[:2],best['way']['z']],R,'leave',tol=.02);S=fresh('other%d'%attempt);continue
            if not ok and log[-1]['error_mm']>10:
                note['failed']='descent blocked';lost.append((rel,g['yaw']));h.follow(W[-2][0],A,'back out',tol=.02);S=fresh('again%d'%attempt);continue
            lost.append((rel,g['yaw']));r['grabs']=r.get('grabs',0)+1;M.Hand.settle(h,a,A,'settle');off=np.linalg.norm(a-h.pose()[0])
            h.grip(1,32,'close',(a,A)if off<.010 else None);held=h.gap();note['held_mm']=round(1000*held,1);good=held>max(.0032,.35*g['width']);low=(a,A)
            if best['place']:w=best['place']['way']['way'];nl=best['place']['way']['lead'];up=w[:nl];w=w[nl:]
            else:
                u=src.get('pull',0.);z=max(.10,src.get('lift',0.));up=[(a+[0,0,.03],A),(a+[-u,0,.05],A),(a+[-u,0,z],A)]if u else[(a+[0,0,.03],A),(a+[0,0,z],A)]
            if good:
                try:
                    M.haul(h,up,'lift',max(.0029,.5*held),note,lambda k,last:.015 if k==0 else .022,lambda k,last:.015 if last else .008,strict=False,reflex=not src.get('swing'));good=h.gap()>max(.0029,.5*held)
                except Stop as e:
                    if str(e)!='slipped':raise
                    good=False;lost[-1]=(rel,g['yaw'],.022)
            if good:
                S2=see.Scene()
                for c,f in M.look(grab,'lift%d'%attempt):S2.add(f,h.q,c,hold=True)
                Q=S2.points()[0];m0=np.median(src['pts'],0);left=(np.linalg.norm(Q[:,:2]-m0[:2],axis=1)<.02)&(abs(Q[:,2]-src['pts'][:,2].max())<.008);note['remaining']=int(left.sum());good=left.sum()<6
            if not good:
                note['failed']='not held';h.grip(0,12,'reopen');p,R=h.pose();h.up(max(p[2],best['way']['z']),'rise',R);S=fresh('retry%d'%attempt);continue
            lim=max(.0029,.45*held);r['stage']='place'
            try:
                if best['place']is None:
                    p,A=h.pose();z=max(O.HOME[2],p[2]);h.up(z,'carry up',A);z=max(1.2,h.pose()[0][2]);h.follow(np.r_[O.HOME[:2],z],A,'carry in',tol=.02,cap=.03,hold=lim)
                    back=see.tob(h.s,np.r_[h.home0,0.])[:2];moved=np.linalg.norm(back)>.02
                    if moved:h.travel(back,'carry base home')
                    if h.gap()<lim:raise Stop('slipped')
                    src=dict(src)
                    if moved:S2=see.Scene()
                    S=O.seen(S2,h,grab,'carry%d'%attempt,hold=True);n3=note.setdefault('put',{});dst=find(S,n3,src)[1]
                    for k in(0,1):
                        if dst is not None:break
                        y0=h.yaw();h.turn(y0+(-.6,.6)[k]);O.seen(S,h,grab,'far%d'%k,hold=True);h.turn(y0,'turn back');dst=find(S,n3,src)[1]
                    if dst is None:raise Stop('destination not seen with the object in hand')
                    to=O.where_to_put(S,src,dst,g,best['R'],h,note,O.wide())
                    for k in range(3):
                        if to is None or np.hypot(*to['off'])<.01:break
                        note.setdefault('put_off',[]).append(to['off']);h.travel(to['off'],'carry base')
                        if h.gap()<lim:raise Stop('slipped')
                        O.seen(S,h,grab,'near%d%d'%(attempt,k),hold=True);dst=find(S,n3,src)[1]
                        if dst is None:raise Stop('destination lost')
                        to=O.where_to_put(S,src,dst,g,best['R'],h,note,[(0.,0.),(0.,.08),(0.,-.08),(-.08,0.),(0.,.16),(0.,-.16),(-.16,0.),(-.08,.16),(-.08,-.16)])
                    if to is None or np.hypot(*to['off'])>.01:raise Stop('no reachable clear placement')
                    best['place']=to['place'];w=to['place']['way']['way']
                ok=M.haul(h,w,'carry',lim,note,lambda i,last:.018,lambda i,last:.006 if last else .015,end='lower',probe=.03,reflex=not src.get('swing'))
                if not ok and log[-1]['error_mm']>45:raise Stop('carry stalled')
            except Stop as e:
                if str(e)not in('slipped','carry stalled')or r.setdefault('hard',0)>=3:raise
                r['hard']+=str(e)=='carry stalled';note['failed']=str(e);p,R=h.pose()
                if str(e)=='carry stalled'and h.gap()>=lim:      # take it back over the way it came, let go low, and plan another way
                    try:h.back(max(0,len(h.trail)-30),'bring back',hold=lim,cap=.016)
                    except Stop as e2:
                        if str(e2)!='slipped':raise
                h.grip(0,14,'reopen');p,R=h.pose();h.up(min(1.40,p[2]+.10),'rise',R);r['stage']='pick';S=fresh('drop%d'%attempt);continue
            note['drop']=best['place']['drop']
            if hold_steps:
                p,R=h.pose()
                for _ in range(hold_steps):q,A=h.pose();h.tick(np.clip(p-q,-.02,.02),np.clip(Rot.from_matrix(R@A.T).as_rotvec(),-.1,.1),'hold there')
            h.grip(0,14,'release');r['stage']='retreat';p,R=h.pose();h.follow(best['place']['exit']+p-best['place']['p'],R,'retreat',tol=.02,cap=.035)
            r['at_last']=see.tow(h.s,np.r_[best['place']['p'][:2],0.])[:2];return dict(r,reason='placed',steps=h.n-begin)
        raise Stop('attempts used')
    except Stop as e:return dict(r,reason=str(e),steps=h.n-begin)
    except(TypeError,ValueError,IndexError,KeyError,np.linalg.LinAlgError)as e:import traceback;return dict(r,reason='error '+repr(e),trace=traceback.format_exc()[-900:],steps=h.n-begin)
    finally:leg.pop('pick',None);leg.pop('nested',None)
