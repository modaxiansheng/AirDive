"""Close one or two side-hinged doors of a wall cabinet that stands open.
The front line and the sides of the cabinet come from its shelf; a door is a thin upright sheet that starts at one side of that front line.
The closed fist goes round the free edge below or beside the door, touches the outer face and follows the circle about the hinge until the door is flush.
Inputs: instruction, RGB-D, calibration, proprioception."""
import re
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan
from pick import Hand,Stop,Done
def accepts(text):
    t=' '.join(re.sub(r'[^a-z ]+',' ',text.casefold()).split())
    return re.fullmatch(r'(?:please )?(?:close|shut) (?:both )?(?:the )?(?:(?:double )?(?:cabinet|cupboard)(?: doors?)?|doors? of the (?:cabinet|cupboard))(?: (?:fully|completely))?',t)is not None
def sheet(P,H,side,z0,own=None,most=None):
    """Best upright sheet that starts at hinge H (x,y). side +1: hinge on the left, -1: on the right. Angle 0 is closed.
    own: width of a door that was seen open before; then only this door is measured, closed or not."""
    tall=float(np.quantile(P[:,2],.998));k=(P[:,2]>z0)&(P[:,2]<z0+.42);q=P[k][:,:2]-H;z=P[k][:,2];R=np.linalg.norm(q,axis=1);k=(R>.05)&(R<(.62 if own is None else own+.01))&(q[:,0]<.025);q,R,z=q[k],R[k],z[k];best=None
    if len(q)<60:return None
    for th in np.deg2rad(np.arange(20 if own is None else -6,136,2.)):
        if most is not None and th>most:break
        d=np.array([-np.sin(th),-side*np.cos(th)]);o=np.array([-np.cos(th),side*np.sin(th)]);on=(abs(q@o)<(.014 if th>.3 else .026))&(q@d>0);s=q[on]@d;v=z[on]
        if on.sum()<50:continue
        b=np.unique((s/.02).astype(int));run=b[0];w=run
        if run>4:continue
        for x in b[1:]:
            if x-w>3:break
            w=x
        w=(w+1)*.02;near=s<w
        if w<.14 or len(np.unique((v[near]/.02).astype(int)))<6:continue      # a board edge is not a door
        n=int(near.sum());c=n*min(w,.45)
        if own is not None and th<.25:                       # called closed only when most of its face is really seen
            if len(set(zip((s[near]/.02).astype(int).tolist(),((v[near]-z0)/.02).astype(int).tolist())))<.40*(own/.02)*(max(.10,min(.40,tall-z0))/.02):continue
        if best is None or c>best['v']:
            e,V=np.linalg.eigh(np.cov(q[on][near].T));t=V[:,1]*np.sign(V[:,1]@d);fit=np.arctan2(-t[0],-side*t[1])           # the direction of the sheet itself, whatever its thickness
            best=dict(v=c,th=float(fit if abs(fit-th)<.12 else th),w=float(min(w,np.quantile(s[near],.99))),n=n,side=side,H=np.asarray(H,float))
    if best:best['th']=max(0.,best['th'])
    return best
def find(S,note,z=None,known=None,inside=None):
    """Open doors of the cabinet right ahead, in the base frame. known=(view, shelf, doors) from an earlier look stands in when a door hides the shelf."""
    import enclose
    P=S.points()[0];sh=[s for s in enclose.shelves(S,'cabinet',note)if z is None or abs(s['z']-z)<.03];old=[]
    if known is not None:
        k=enclose.move_shelf(known[1],known[0],S.ref);j=[s for s in sh if abs(s['front']-k['front'])<.06 and abs(s['z']-k['z'])<.03 and min(s['y1'],k['y1'])>max(s['y0'],k['y0'])]
        for s in j:k.update(y0=min(k['y0'],s['y0']),y1=max(k['y1'],s['y1']))
        sh=[k];old=[dict(d,H=see.tob(S.ref,see.tow(known[0],np.r_[d['H'],0.]))[:2])for d in known[2]]if len(known)>2 else[]
    if not sh:return None,[]
    s=min(sh,key=lambda s:(round(s['z'],1),abs((s['y0']+s['y1'])/2)));out=[]
    if old:
        for d in old:
            c=sheet(P,d['H'],d['side'],s['z']+.02,d['w'],d.get('most'))
            out.append(dict(c,w=d['w'],**({'most':d['most']}if'most'in d else{}))if c else dict(d))                # not in view: as it was
    else:
        # doors hang anywhere along the front edge: an open shelf or a second cabinet can lie beside the one with the doors
        ys=np.arange(s['y0']-.04,s['y1']+.045,.02);best=lambda y,side:max((x for x in(sheet(P,np.array([s['front']+dx,y]),side,s['z']+.02)for dx in(-.02,0.))if x),key=lambda x:x['v'],default=None)
        A=[(y,best(y,1),best(y,-1))for y in ys];v=np.array([max(p['v']if p else 0,m['v']if m else 0)for _,p,m in A]);c=[]
        for i in np.argsort(-v):
            if v[i]>40 and all(abs(ys[i]-ys[j])>.13 for j in c):c.append(i)
        c=[i for i in c if v[i]>.12*v[c[0]]]if c else[]
        fit=lambda d:d is not None and(d['H'][1]-d['w']>s['y0']-.10 if d['side']>0 else d['H'][1]+d['w']<s['y1']+.10)
        if inside is not None:                                  # something came out of this cabinet: its door covers that place
            yi=float(see.tob(S.ref,inside)[1]);old_fit=fit;fit=lambda d:old_fit(d)and-.03<(d['H'][1]-yi)*d['side']<d['w']+.62
        cover=lambda d:inside is None or-.03<(d['H'][1]-yi)*d['side']<d['w']+.16
        lo=[i for i in c if A[i][2]and fit(A[i][2])];hi=[i for i in c if A[i][1]and fit(A[i][1])];pair=None
        for i in lo:
            for j in hi:                                        # two doors that meet in the middle
                gap=ys[j]-ys[i];w=A[i][2]['w']+A[j][1]['w']
                if gap>.3 and .62*w<gap<1.30*w:
                    q=v[i]+v[j]-900*abs((ys[i]+ys[j])/2)
                    if pair is None or q>pair[0]:pair=(q,i,j)
        if pair:out=[A[pair[2]][1],A[pair[1]][2]]
        elif c:
            o=[(v[i]*(1.-min(.6,abs(ys[i]-(s['y1']if k==1 else s['y0'])))),A[i][k])for i in c for k in(1,2)if A[i][k]and fit(A[i][k])and cover(A[i][k])]
            if o:out=[max(o,key=lambda t:t[0])[1]]
    for d in out:d['z']=s['z']
    note['doors']=[dict(side=d['side'],hinge=d['H'].round(3).tolist(),deg=round(float(np.rad2deg(d['th'])),1),w=round(d['w'],3),n=d['n'])for d in out];return s,out
def spot(d,th,r,press):
    """Fist position and yaw that touch the outer face at distance r from the hinge, for door angle th."""
    s=d['side'];u=np.array([-np.sin(th),-s*np.cos(th)]);o=np.array([-np.cos(th),s*np.sin(th)]);return d['H']+r*u-press*o,-s*th
def fist(yaw,roll):
    z=np.array([np.cos(yaw),np.sin(yaw),0.]);x=np.array([-np.sin(yaw),np.cos(yaw),0.]);return np.stack((x,np.cross(z,x),z),1)@Rot.from_euler('z',roll).as_matrix()
def go_home(h,home):
    """To the first posture. When an open door is in the way, the base goes back first, along the door, and the hand after it."""
    for k in range(3):
        if h.follow(home[0],home[1],'arm home',tol=.03,rot=.2)or h.log[-1]['error_mm']<60:return True
        if k<2:p,R=h.pose();h.follow(np.r_[max(.28,p[0]-.10),p[1]*.7,min(p[2],1.15)],R,'arm in',tol=.03,rot=.3);h.drive(np.array([-.18,0.]),'base back')
    return False
class Closer:
    def __init__(self,h,grab,rep):
        self.h=h;self.grab=grab;self.rep=rep;self.k=0;rep.setdefault('doors',[]);self.base0=see.tow(h.s,np.zeros(3));self.ahead=see.tow(h.s,np.array([1.,0,0]))-self.base0;self.home=h.pose()
    def scene(self,first=None):
        S=see.Scene()
        for c in('left','right'):
            if c=='left'and first is not None:v=first
            else:self.k+=1;v=self.grab('d%d_%s'%(self.k,c),camera=c)
            S.add(v,self.h.q)
        return S
    def plan(self,S,d,skip=()):
        """Base shift, way in and arc, all judged with kinematics before moving."""
        h=self.h;P=S.points()[0];z0=h.s['base'][2];p0,R0=h.pose();notes=[];best=None;H3=np.r_[d['H'],0.]
        q2=P[:,:2]-d['H'];u=np.array([-np.sin(d['th']),-d['side']*np.cos(d['th'])]);o=np.array([-np.cos(d['th']),d['side']*np.sin(d['th'])])
        door=(abs(q2@o)<.07)&(q2@u>-.01)&(q2@u<d['w']+.04)&(P[:,2]>d['z']-.12);rest=P[~door];top=max(d['z']+.40,float(np.quantile(P[door][:,2],.99))if door.sum()>50 else 0.);face=np.concatenate([np.c_[np.linspace(.0,d['w'],27)[:,None]*u-.010*o+d['H'],np.full(27,z)]for z in np.arange(d['z']-.02,top,.02)])
        cand=[]
        for X in(.40,.48,.56,.64,.72):
            for Y in(-.50,-.38,-.26,-.14,0.,.14,.26):
                off=np.array([d['H'][0]-X,d['H'][1]-d['side']*Y])
                if (see.tow(h.s,np.r_[off,0.])-self.base0)@self.ahead>.02:continue
                cand.append((np.linalg.norm(off),off))
        cand.sort(key=lambda x:x[0]);n=0;self.count={};side=d['side']
        for cost,off in cand:
            o3=np.r_[off,0.];dd=dict(d,H=d['H']-off);Rt=Rd=None;used=0
            for r,zz,f,roll in[(r,zz,f,roll)for f in(.55,.8,.3)for r in(.55*d['w'],.70*d['w'],.85*d['w'],.42*d['w'])for zz in(d['z']+.07,d['z']+.14)for roll in(0.,np.pi/2,-np.pi/2,np.pi)]:
                if used>=4:break
                lim=self.arc(dd,r,zz,f,roll,z0)
                if lim is None:continue
                used+=1;n+=1;Rt=Rt or plan.Router(P-o3,z0,h.q);Rd=Rd or plan.Router(face-o3,z0,h.q,0.);p,y=spot(dd,d['th'],r,-.055);end=np.r_[p,zz];R1=fist(y*f,roll)
                for k,W in enumerate(self.ways(dd,p0,R0,end,R1)):
                    if k in skip:continue
                    q,x,R=h.q,p0,R0;good=True
                    for b,Rb in W:
                        q,why,fr,l=Rt.leg(q,x,R,b,Rb,.0,tolerate=3)
                        if q is None:good=False;notes.append((off.round(2).tolist(),k,why,round(fr,2)));self.count[why]=self.count.get(why,0)+1;break
                        x,R=b,Rb
                    q,x,R=h.q,p0,R0
                    for b,Rb in(W if good else[]):          # the door itself is in the way as well
                        q,why,fr,l=Rd.leg(q,x,R,b,Rb,.0,tolerate=0)
                        if q is None:good=False;why='door '+why;notes.append((off.round(2).tolist(),k,why,round(fr,2)));self.count[why]=self.count.get(why,0)+1;break
                        x,R=b,Rb
                    if good:return dict(off=off,r=r,z=zz,f=f,roll=roll,way=W,lim=lim,k=k),notes
            if n>70:break
        return None,notes+[('arcs',n,self.count)]
    def ways(self,d,p0,R0,end,R1):
        """From the start posture to the outer side of the door: under it, or round its free edge."""
        s=d['side'];u=np.array([-np.sin(d['th']),-s*np.cos(d['th'])]);E=d['H']+d['w']*u;zz=end[2];low=min(p0[2],d['z']-.27);low2=min(p0[2],d['z']-.17)
        mid=Rot.from_rotvec(.5*Rot.from_matrix(R1@R0.T).as_rotvec()).as_matrix()@R0;W=[[(end,R1)]]
        for side in(.08,.17):
            o=end[:2]+np.array([-.02,s*side])
            for lo in(low2,low):
                for x in(p0[0],.30):W.append([(np.r_[x,p0[1],lo],R0),(np.r_[x,o[1],lo],mid),(np.r_[o,lo],R1),(np.r_[o,zz],R1),(end,R1)])
            f=max(.20,E[0]-.17)
            if E[0]>.36:W.append([(np.r_[f,p0[1],low2],R0),(np.r_[f,o[1],zz],R1),(np.r_[o,zz],R1),(end,R1)])
        return W
    def arc(self,d,r,zz,f,roll,z0):
        """Joint margin over the whole circle, or None when the arm cannot follow it or would touch the door."""
        q=arm.START;Q=[];lim=9.;ths=np.linspace(d['th'],0.,9)
        for i,th in enumerate(ths):
            p,y=spot(d,th,r,-.0093 if i else -.055);q,e,w,l=arm.solve(q,np.r_[p,zz]-[0,0,z0],fist(y*f,roll),n=90 if not i else 30);lim=min(lim,l)
            if e>.006 or w>.05 or l<.04:return None
            Q.append(q)
        for th,q in zip(ths,Q):      # the door itself must not meet the arm
            a=np.linspace(.0,d['w'],14)[:,None]*np.array([-np.sin(th),-d['side']*np.cos(th)])-.012*np.array([-np.cos(th),d['side']*np.sin(th)])+d['H'];W=np.concatenate([np.c_[a,np.full(len(a),z)]for z in np.arange(d['z']-.02,d['z']+.40,.04)])
            if plan.body(W,q,z0,.0)>0:return None
            p=arm.chain(q)
            if sum(plan.touching(W,p[0]+[0,0,z0],p[1],.0,.0,.0))>0:return None
        return lim
    def push(self,d,a):
        """Follow the door's circle. The reference waits for the hand; at the end it presses on until nothing moves."""
        h=self.h;th=d['th'];still=0;last=h.pose()[0];n=0;dn=.035
        while n<170:
            p,y=spot(d,th,a['r'],-.0093 if th>.02 else .035);goal=np.r_[p,a['z']];RR=fist(y*a['f'],a['roll']);x,R=h.pose();e=goal-x
            h.tick(np.clip(1.2*e,-.05,.05),np.clip(1.1*Rot.from_matrix(RR@R.T).as_rotvec(),-.35,.35),'push door');n+=1;x2=h.pose()[0];m=np.linalg.norm(x2-last);last=x2
            if np.linalg.norm((goal-x2)[:2])<.045 and th>0:th=max(0.,th-dn)
            still=still+1 if m<.0010 else 0
            if still>=(22 if th<=0 else 30):break
        q=h.pose()[0][:2]-d['H'];return dict(steps=n,ref_deg=round(np.rad2deg(th),1),hand_from_front_mm=round(1000*float(q[0]),1))
    # ---- a door whose outer side cannot be reached (fridge, hood, wall beside it): taken by its free edge and swung in front of the cabinet
    def rim(self,S,d,keep=False):
        """Free edge measured again: width to the edge, and how far the seen face lies off the fitted sheet."""
        P=S.points()[0];q=P[:,:2]-d['H'];u=np.array([-np.sin(d['th']),-d['side']*np.cos(d['th'])]);o=np.array([-np.cos(d['th']),d['side']*np.sin(d['th'])]);a,b=q@u,q@o
        k=(abs(b)<.035)&(P[:,2]>d['z']-.02)&(P[:,2]<d['z']+.28)&(a>.5*d['w'])&(a<d['w']+.10)
        if k.sum()<30:return dict(d,off=0.)
        w=float(np.quantile(a[k],.985));w=float(np.clip(w,d['w']-.03,d['w']+.015))if keep else min(w,d['w']+.05);e=k&(a>w-.06);return dict(d,w=w,off=float(np.median(b[e]))if e.sum()>8 else 0.)
    def hold(self,d,th,roll,deep=.013):
        u=np.array([-np.sin(th),-d['side']*np.cos(th)]);o=np.array([-np.cos(th),d['side']*np.sin(th)]);p=d['H']+(d['w']-deep)*u+(d.get('off',0.)+.009)*o;return p,fist(np.arctan2(-u[1],-u[0]),roll),-u
    def plan_pull(self,S,d,near=False):
        h=self.h;P=S.points()[0];z0=h.s['base'][2];p0,R0=h.pose();q2=P[:,:2]-d['H'];u=np.array([-np.sin(d['th']),-d['side']*np.cos(d['th'])]);o=np.array([-np.cos(d['th']),d['side']*np.sin(d['th'])]);C={}
        def no(w):C[w]=C.get(w,0)+1
        door=(abs(q2@o)<.07)&(q2@u>-.02)&(q2@u<d['w']+.05)&(P[:,2]>d['z']-.14);rest=P[~door];ths=np.linspace(d['th'],.55,8);cand=[]
        for X in(0.,-.10,-.20,-.30,-.40,-.50):
            for Y in(0.,.08,-.08,.16,-.16,.26,-.26,.36,-.36):
                if near and np.hypot(X,Y)>.20:continue
                E=self.hold(d,d['th'],0.)[0]-[X,Y]
                if E[0]<.27 or np.hypot(*E)>.85:continue
                cand.append((np.hypot(X,Y),np.array([X,Y])))
        cand.sort(key=lambda x:x[0]);n=0
        for cost,off in cand:
            o3=np.r_[off,0.];dd=dict(d,H=d['H']-off);Rt=plan.Router(rest-o3,z0,h.q);Pd=rest-o3
            for zz in(d['z']+.06,d['z']+.11,d['z']+.17,d['z']+.01):
                for roll in(0.,np.pi):
                    q=arm.START;ok=True;lim=9.;pre=None
                    for i,th in enumerate(ths):
                        p,R,a=self.hold(dd,th,roll);x=np.r_[p,zz]
                        if not i:
                            pre=(x-.11*np.r_[a,0.],R)
                            q,e,w,l=arm.solve(q,pre[0]-[0,0,z0],R,n=90)
                            if e>.006 or w>.05 or l<.03:no('pre');ok=False;break
                        q,e,w,l=arm.solve(q,x-[0,0,z0],R,n=40);lim=min(lim,l)
                        if e>.006 or w>.05 or l<.03:no('reach');ok=False;break
                        W=np.concatenate([np.c_[np.linspace(0.,dd['w']-.03,16)[:,None]*np.array([-np.sin(th),-d['side']*np.cos(th)])+dd['H'],np.full(16,z)]for z in np.arange(d['z']-.02,d['z']+.40,.05)])
                        if plan.body(W,q,z0,.0)>0 or plan.body(Pd,q,z0)>3:no('arm');ok=False;break
                    if not ok:continue
                    n+=1;low=min(p0[2],d['z']-.20);A,RA=pre
                    for W in([(A,RA)],[(np.r_[p0[:2],low],R0),(np.r_[A[:2]-.02*self.hold(dd,d['th'],roll)[2],low],RA),(A,RA)],[(np.r_[min(p0[0],.32),p0[1],A[2]],R0),(np.r_[min(p0[0],.32),A[1],A[2]],RA),(A,RA)]):
                        q,x,R=h.q,p0,R0;good=True
                        for b,Rb in W:
                            q,why,f,l=Rt.leg(q,x,R,b,Rb,plan.OPEN,tolerate=3)
                            if q is None:no('way '+why);good=False;break
                            x,R=b,Rb
                        if good:return dict(off=off,z=zz,roll=roll,way=W,lim=lim),C
            if n>10:break
        return None,C
    def pull(self,S,d):
        """Returns True when the door was swung."""
        h=self.h;note=dict(side=d['side'],pull=True);self.rep['doors'].append(note);d=self.rim(S,d);a,c=self.plan_pull(S,d);note.update(w=round(d['w'],3),face=round(d['off'],3),count=c)
        if a is None:note['why']='no way to the edge';return None
        for k in range(3):
            if np.linalg.norm(a['off'])<.03:break
            H=see.tow(h.s,np.r_[d['H'],0.]);h.drive(a['off'],'base to edge');d=dict(d,H=see.tob(h.s,H)[:2]);S=self.scene();n2={};_,f=find(S,n2,d['z'],self.known)
            f=[x for x in f if x['side']==d['side']and np.linalg.norm(x['H']-d['H'])<.12 and abs(x['th']-d['th'])<.4];d=self.rim(S,dict(f[0],w=d['w'])if f else d,True);a,c=self.plan_pull(S,d,True);note.setdefault('again',[]).append(dict(deg=round(float(np.rad2deg(d['th'])),1),H=d['H'].round(3).tolist(),w=round(d['w'],3),face=round(d['off'],3),count=c))
            if a is None:note['why']='no way to the edge from there';return False
        h.grip(0,1,'open');note['z']=round(a['z'],3)
        for x,R in a['way']:
            if not h.follow(x,R,'to edge',tol=.012,rot=.08)and h.log[-1]['error_mm']>40:note['why']='stopped on the way';self.off_edge(None);return False
        p,R,ax=self.hold(d,d['th'],a['roll']);h.follow(np.r_[p,a['z']],R,'over edge',tol=.008,rot=.08,cap=.015);h.grip(1,12,'hold edge');note['gap_mm']=round(1000*h.gap(),1)
        if h.gap()<.005:note['why']='edge not between the fingers';h.grip(0,6,'open');self.off_edge(-ax);return False
        th=d['th'];still=0;last=h.pose()[0];n=0
        while n<170:
            p,R,ax=self.hold(d,max(.5,th),a['roll']);x,Rn=h.pose();e=np.r_[p,a['z']]-x;h.tick(np.clip(1.2*e,-.045,.045),np.clip(1.1*Rot.from_matrix(R@Rn.T).as_rotvec(),-.35,.35),'swing door');n+=1;x2=h.pose()[0];m=np.linalg.norm(x2-last);last=x2
            if h.gap()<.004:note['slipped']=round(float(np.rad2deg(th)),1);break
            if np.linalg.norm((np.r_[p,a['z']]-x2)[:2])<.05:
                if th<=.5:break
                th-=.03
            still=still+1 if m<.0010 else 0
            if still>=25:break
        self.swung=float(th);note['swung_to']=round(float(np.rad2deg(th)),1);note['steps']=n;h.grip(0,8,'open');self.off_edge(-ax);return th<d['th']-.25
    def off_edge(self,away):
        h=self.h;p,R=h.pose()
        if away is not None:h.follow(p+.12*np.r_[away,0.],R,'leave edge',tol=.02,rot=.2);p,R=h.pose()
        h.follow(np.r_[max(.26,min(.40,p[0]-.04)),p[1]*.7,min(p[2],1.18)],R,'back off',tol=.03,rot=.3);go_home(h,self.home)
    def close_all(self,first=None,z=None,limit=9,known=None,inside=None):
        h=self.h;S=self.scene(first);note={};shelf,ds=find(S,note,z,known,inside);self.rep['doors'].append(note);h.close=1.
        if shelf is None or sum(d['w']for d in ds)<.8*(shelf['y1']-shelf['y0']):          # too close to see the doors whole: step back once
            h.drive(np.array([-.30,0.]),'step back');S=self.scene();note={};shelf,ds=find(S,note,z,known,inside);self.rep['doors'].append(note)
        if shelf is None:return'no open cabinet seen'
        if not ds:return'no open door seen'
        known=(dict(S.ref),shelf,ds);again=False;pushed={};stuck={};pulled={};zs=shelf['z'];from enclose import move_shelf as move
        for t in range(limit):
            ds=[d for d in ds if d['th']>.045]
            if not ds and not again and sum(d['w']for d in known[2])<.8*(known[1]['y1']-known[1]['y0']):      # the closed doors do not cover the shelf: another one may stand open, unseen so far
                again=True;S=self.scene();note=dict(again=True);_,more=find(S,note,zs);self.rep['doors'].append(note)
                ds=[d for d in more if d['th']>.35 and all(d['side']!=k['side']or np.linalg.norm(see.tow(S.ref,np.r_[d['H'],0.])-see.tow(known[0],np.r_[k['H'],0.]))>.12 for k in known[2])]
                if ds:known=(dict(S.ref),move(known[1],known[0],S.ref),[dict(k,H=see.tob(S.ref,see.tow(known[0],np.r_[k['H'],0.]))[:2],th=0.)for k in known[2]]+ds)
            if not ds:return'no open door left'
            best=None;self.known=known
            for d in ds:
                a,n=self.plan(S,d,stuck.get(d['side'],()));self.rep['doors'].append(dict(side=d['side'],plan=None if a is None else{k:a[k]for k in('off','r','z','f','roll','k')},why=n[-10:]))
                v=None if a is None else float(np.linalg.norm(a['off']))-(.5 if d['th']>.5 else 0.)+(1. if d['th']<.16 and pushed.get(d['side'])else 0.)          # nearly shut and pushed already: the open one first
                if a is not None and(best is None or v<best[2]):best=(d,a,v)
            hard=[d for d in ds if d['th']>.85 and pulled.get(d['side'],0)<2]if best is None or(np.linalg.norm(best[1]['off'])>.32 and best[0]['th']>.85)or best[0]['th']<.16 else[]
            if hard:
                done=None
                for d in hard:
                    pulled[d['side']]=pulled.get(d['side'],0)+1;done=self.pull(S,d)
                    if done is not None:break
                if done is not None:
                    if done:known=(known[0],known[1],[dict(k,most=self.swung+.65,th=self.swung)if k['side']==d['side']else k for k in known[2]])          # it is not further open than it was let go: what stands behind it is something else
                    S=self.scene();note={};_,ds=find(S,note,d['z'],known);self.rep['doors'].append(dict(note,after='pull'));h.close=1.;continue
            if best is None:return'no way to push the door'
            d,a,_=best;H=see.tow(h.s,np.r_[d['H'],0.]);zs=d['z']
            h.grip(1,8,'fist')
            if np.linalg.norm(a['off'])>.03:h.drive(a['off'],'base to door')
            base=d['H']-a['off'];d=dict(d,H=see.tob(h.s,H)[:2])
            if np.linalg.norm(a['off'])>.20:          # another place, other neighbours: look and plan the way again
                S=self.scene();note={};_,d2=find(S,note,zs,(known[0],known[1],[dict(x)for x in known[2]]));self.rep['doors'].append(dict(note,near=True));d2=[x for x in d2 if x['side']==d['side']and np.linalg.norm(x['H']-d['H'])<.10 and abs(x['th']-d['th'])<.5]
                d=d2[0]if d2 else d;a2,n2=self.plan(S,d,stuck.get(d['side'],()))
                if a2 is not None and np.linalg.norm(a2['off'])<.20:
                    H=see.tow(h.s,np.r_[d['H'],0.]);a=a2
                    if np.linalg.norm(a['off'])>.03:h.drive(a['off'],'base again')
                    base=d['H']-a['off'];d=dict(d,H=see.tob(h.s,H)[:2])
            sh=d['H']-base          # what the base missed
            ok=True
            for x,R in a['way']:
                ok=h.follow(x+np.r_[sh,0.],R,'to door',tol=.012,rot=.10)
                if not ok and h.log[-1]['error_mm']>50:break
            else:ok=True
            if not ok:          # something unseen is in the way: back, and another way next time
                stuck.setdefault(d['side'],set()).add(a['k']);p,R=h.pose();h.follow(np.r_[max(.28,p[0]-.08),p[1]*.8,min(p[2],1.22)],R,'back off',tol=.03,rot=.2);go_home(h,self.home)
                S=self.scene();note={};_,ds=find(S,note,zs,known);self.rep['doors'].append(dict(note,stuck=a['k']));continue
            pushed[d['side']]=True
            r=self.push(d,a);self.rep['doors'].append(dict(side=d['side'],push=r))
            p,R=h.pose();h.follow(p-[.14,0,0],R,'leave door',tol=.02,rot=.15);p,R=h.pose();h.follow(np.r_[max(.28,p[0]-.10),p[1]*.8,min(p[2],1.30)],self.home[1],'down',tol=.03,rot=.2)
            S=self.scene();note={};_,ds=find(S,note,zs,known);self.rep['doors'].append(note)
        return'tries used'
def run(text,v,send,grab,budget,judge=None):
    if not accepts(text):return dict(reason='unsupported instruction')
    log=[];rep=dict(text=text,log=log);h=Hand(v,send,budget,log)
    try:rep['reason']=Closer(h,grab,rep).close_all(v)
    except Done:rep['reason']='native end'
    except Stop as e:rep['reason']='stopped: '+str(e)
    rep['steps_used']=h.n;return rep
