"""Pull a drawer open. The handle is the top raised thing on the vertical cabinet face under the counter on the named side; it is measured
in RGB-D of the robot's own cameras, held with one finger above and one below, and drawn out mainly with the mobile base."""
import re
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan
from hand import Stop,Done
from common import Job,level
C=.005
def side(text):
    m=re.fullmatch(r'(?:fully )?(?:open|pull open|pull out) the (left|right) drawer',' '.join(text.casefold().strip(' .!').split()));return m and(1 if m[1]=='left'else -1)
def flat(p):
    """Normal of each pixel from its neighbours, not oriented."""
    a=np.full_like(p,np.nan);b=a.copy();a[:,1:-1]=p[:,2:]-p[:,:-2];b[1:-1]=p[2:]-p[:-2];n=np.cross(a,b);return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-12)
def faces(S):
    P,N=[],[]
    for w in S.views:
        q=see.tob(S.ref,w['world']);n=flat(q);k=w['mask']&np.isfinite(n).all(-1);P.append(q[k]);N.append(n[k])
    return np.concatenate(P),np.concatenate(N)
def handles(S,sg,note):
    """Raised parts of the cabinet face on side sg (+1 left), top row only, as list sorted by distance from the robot's middle."""
    P,N=faces(S);cl=S.points();top=see.counter(cl[0],cl[2]);note['counter']=top
    if top is None:top=.92
    u=sg*P[:,1];k=(u>.08)&(u<1.05)&(P[:,2]<top-.05)&(P[:,2]>top-.55)&(P[:,0]>.12)&(P[:,0]<1.0);P,N,u=P[k],N[k],u[k]
    v=(abs(N[:,0])>.93)&(abs(N[:,2])<.25)
    if v.sum()<150:note['why']='no face';return []
    h,e=np.histogram(P[v,0],np.arange(.1,1.0,.004));h=np.convolve(h,[1,1,1],'same');best=e[h.argmax()]+.002
    # Cabinet fronts of one row are level. Appliances beside them may stand further out: the face is the most common depth, handles are measured against it.
    x0=float(np.median(P[v&(abs(P[:,0]-best)<.006),0]));note['face']=round(x0,3);note['face_n']=int(h.max())
    rise=x0-P[:,0];m=(rise>.012)&(rise<.085);n=(int(1.0/C),int(.6/C));R=np.zeros(n,bool);X=np.full(n,np.nan);F=np.zeros(n,bool)
    i=((u-.05)/C).astype(int).clip(0,n[0]-1);j=((P[:,2]-(top-.55))/C).astype(int).clip(0,n[1]-1);R[i[m],j[m]]=True
    f=abs(rise)<.012;F[i[f],j[f]]=True
    o=np.argsort(-P[m,0]);X[i[m][o],j[m][o]]=P[m,0][o]      # nearest to the robot wins
    lab,c=nd.label(nd.binary_dilation(R,np.ones((3,3))));lab=lab*R;out=[]
    for s in range(1,c+1):
        g=lab==s;ii,jj=np.nonzero(g)
        if len(ii)<5:continue
        a,b=ii.min()*C+.05,(ii.max()+1)*C+.05;zz=jj*C+top-.55+C/2;lo,hi=zz.min()-C/2,zz.max()+C/2
        q=dict(u=[a,b],z=[lo,hi],w=b-a,h=hi-lo,n=len(ii))
        # A handle stands alone on the face: face is seen below it, beyond the strip that the handle itself hides from a camera above.
        below=max([F[ii.min():ii.max()+1,max(0,jj.min()-t-5):max(1,jj.min()-t)].mean()for t in(0,5,10,15,20)]);q['below']=float(below)
        kind='bar'if q['w']>.035 and q['h']<.062 and q['w']>1.4*q['h'] and q['w']<.60 else'knob'if .010<q['w']<.05 and .008<q['h']<.05 else None
        if kind is None or below<(.33 if kind=='bar'else .5)or len(ii)<(12 if kind=='bar'else 5):note.setdefault('not',[]).append([round(float(x),3)for x in(a,b,lo,hi,below)]);continue
        k=m&(lab[i,j]==s);q['kind']=kind;q['pts']=P[k];out.append(q)
    if not out:note['why']='no handle';return []
    zt=max(q['z'][1]for q in out);out=[q for q in out if q['z'][1]>zt-.07]
    for q in out:
        y=q['pts'][:,1];mid=(np.quantile(y,.02)+np.quantile(y,.98))/2;q['cut']=False
        near=q['pts'][abs(y-mid)<max(.012,.2*q['w'])];front=float(np.quantile(near[:,0],.05));bar=near[near[:,0]<front+.016]
        q['c']=np.array([front+.007,mid,(np.quantile(bar[:,2],.05)+np.quantile(bar[:,2],.95))/2])
    out.sort(key=lambda q:abs(q['c'][1]))
    note['handles']=[[q['kind'],*q['c'].round(3).tolist(),round(q['w'],3),round(q['h'],3),q['n'],round(q['below'],2)]for q in out]
    return out
def select(H):
    """The robot stands beside the drawer it can pull out: a drawer closer than a base half-width plus its own near half would hit the robot."""
    far=[q for q in H if abs(q['c'][1])>.27];return (far or H or[None])[0]

def line(c,tilt,flip):
    """Hand poses to a low handle beside the robot: across at a safe height with the hand pointing down, down in front of the work top's edge, level, in.
    Asked straight from the start posture the shoulder folds the wrong way; in this order every joint keeps its room."""
    x,y,z=c;F=np.diag([flip,flip,1.]);b=x-.115
    return[(np.array([min(b+.02,.16),y,max(z+.26,1.05)]),level(1.2)@F),(np.array([b,y,z+.09]),level(.75)@F),(np.array([b,y,z+.012]),level(.5*(.35+tilt))@F),(np.array([x-.055,y,z]),level(tilt)@F),(np.array([x,y,z]),level(tilt)@F)]
def room(c,tilt,flip,z0,q0):
    """Smallest joint room on the way and over the first 18 cm of the pull, or -1 when a pose is out of reach."""
    q=q0;w=9.
    for i,(p,R)in enumerate(line(c,tilt,flip)+[(c-[d,0,0],level(tilt)@np.diag([flip,flip,1.]))for d in(.06,.12,.18)]):
        q,e,r,l=arm.solve(q,p-[0,0,z0],R,n=80)
        if e>.010 or r>.08:return -1.
        w=min(w,l)
    return w
def run(text,v,send,grab,budget,judge=None):
    j=Job(text,v,send,grab,budget);sg=side(text);h=j.h;n=j.note;reason='no handle found'
    try:
        S=j.scene();avoid=[];moved=False;want=None
        for t in range(7):
            info={};n['looks'].append(info);H=handles(S,sg,info)
            if want is not None:H=sorted([x for x in H if np.linalg.norm(x['c']-see.tob(h.s,want))<.08],key=lambda x:np.linalg.norm(x['c']-see.tob(h.s,want)))or H
            q=select(H)if want is None else(H or[None])[0]
            if q is None:
                if t>=3:break
                h.drive(np.array([-.10 if t<2 else 0.,[.12,-.24,.24][t%3]*sg]),'look aside');S=j.scene();moved=True;continue
            c=q['c'];want=see.tow(h.s,c)
            y=abs(c[1]);sh=np.array([0. if .215<c[0]<.283 else c[0]-.250,0. if .35<y<.57 else c[1]-np.sign(c[1])*.47])
            if np.linalg.norm(sh)>.012 and n.get('stands',0)<3:
                n['stands']=n.get('stands',0)+1;moved=moved or abs(sh[1])>.04
                # sideways only with some room in front of the handles
                if abs(sh[1])>.05 and c[0]<.30:h.drive(np.array([-.06,0.]),'back');h.drive(np.array([0.,sh[1]]),'stand aside');h.drive(np.array([sh[0]+.06,0.]),'stand')
                else:h.drive(sh,'stand')
                S=j.scene();continue
            G=[]
            for tilt in(0.,.10,.20):
                for dy in(0.,.2,-.2)if q['w']>.08 else(0.,):
                    for dz in(0.,-.008):
                        p=c+[0.,dy*q['w'],dz]
                        k=sum(np.linalg.norm(p-a)<.004 and abs(tilt-b)<.05 for a,b in avoid)
                        for f in(1.,-1.):
                            w=room(p,tilt,f,j.z0,h.q)
                            if w>=.01:G.append((min(w,.10)*2-.5*tilt-.4*abs(dy)-(3 if dz else 0)*abs(dz)*4-1.*k,p,tilt,f,w))
            if not G:reason='handle out of reach';n['stands']=n.get('stands',0)+1;h.drive(np.array([.02,0.]),'stand');S=j.scene();continue
            _,p,tilt,f,w=max(G,key=lambda g:g[0]);info['plan']=dict(goal=p.round(3).tolist(),tilt=tilt,flip=f,room=round(w,2));way=line(p,tilt,f);avoid.append((p,tilt))
            h.close=0.
            for i,(a,R)in enumerate(way):
                e=i==len(way)-1;ok=h.follow(a,R,['cross','down','level','before','reach'][i],tol=[.03,.02,.012,.010,.006][i],rot=[.2,.15,.08,.06,.06][i],slack=0)
            R=way[-1][1];h.settle(p,R,'settle');a=h.pose()[0];info['off']=(a-p).round(3).tolist()
            def retreat():
                h.close=0.;h.grip(False,8,'open')
                for k in(3,2,0):h.follow(way[k][0],way[k][1],'retreat',tol=.03,rot=.2,slack=-20)
                h.home()
            if abs(a[2]-p[2])>.022 or a[0]<p[0]-.022:reason='approach stalled';retreat();S=j.scene();continue
            h.grip(True,18,'grasp');g=h.gap();info['gap']=round(1000*g,1)
            if g<.003:reason='closed beside the handle';retreat();S=j.scene();continue
            x0=see.tow(h.s,h.pose()[0]);R1=h.pose()[1];M=see.yawmat(h.s['quat']);out=lambda:float(((x0-see.tow(h.s,h.pose()[0]))@M)[0])
            reason='drawer not fully open'
            try:
                # Beside the drawer the arm pulls. In front of it only the base moves, so that the front never comes nearer to the robot.
                if not moved:h.follow(h.pose()[0]-[.27,0,0],R1,'pull',tol=.012,rot=.2,cap=.022,hold=.003)
                for k in range(3):
                    info['out']=round(out(),3);h.drive(np.array([-max(.08,.42-out()),0.]),'pull back');info['out']=round(out(),3)
                    if h.gap()<.003:raise Stop('slipped')
            except Stop as e:
                if str(e)=='budget':raise
                reason='slipped'
            info['out']=round(out(),3);want=see.tow(h.s,h.pose()[0]);h.close=0.;h.grip(False,8,'open');a,R=h.pose();h.follow(a-[.07,0,0],R,'leave',tol=.02);h.home();S=j.scene()
    except(Stop,Done)as e:reason=str(e)
    return dict(n,reason=reason,steps=h.n)
