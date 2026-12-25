"""Close a lowered oven door on the work top. Lip, handle bar under the lip, hinge line and width are measured in RGB-D. The closed fingers go
under the lip, between lip and bar when there is one, and turn with the door about its hinge."""
import re
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan
from hand import Stop,Done
from common import Job,level
TIP=.0093;HALF=.0106
def accepts(text):return re.fullmatch(r'(?:fully )?(?:close|shut) the toaster oven(?: door)?',' '.join(text.casefold().strip(' .!').split()))is not None
def door(S,note):
    P,C,U=S.points();b=see.counter(P,U);note['counter']=b
    if b is None:note['why']='no work top';return None
    H,U2,_=S.bev(b+.42);low=np.isfinite(H)&(H>b+.030)&(H<b+.125);tall=np.isfinite(H)&(H>b+.15);lab,n=nd.label(nd.binary_closing(low,iterations=2)&~tall);best=None
    for s,sl in enumerate(nd.find_objects(lab),1):
        i,j=np.nonzero((lab[sl]==s)&low[sl])
        if len(i)<200:continue
        x=see.xy(i+sl[0].start,j+sl[1].start);y0,y1=np.quantile(x[:,1],[.02,.98])
        if y1-y0<.12:continue
        # The oven body stands right behind the plate, over most of its width.
        J=np.arange(see.NY)[(see.Y0+see.CELL*np.arange(see.NY)>y0)&(see.Y0+see.CELL*np.arange(see.NY)<y1)];X=[]
        for c in J:
            k=np.nonzero(tall[:,c])[0];X+=[see.X0+see.CELL*k[0]]if len(k)else[]
        if len(X)<.35*len(J):continue
        h,e=np.histogram(X,np.arange(0.,1.31,.02));h=h+np.r_[h[1:],0];g=int(h.argmax());xb=float(np.median([a for a in X if e[g]<=a<e[g]+.04]));xf=float(np.quantile(x[:,0],.02))
        if not .10<xb-xf<.45:note.setdefault('not',[]).append([round(xf,3),round(xb,3),round(y0,3),round(y1,3)]);continue
        a=len(i)*see.CELL**2
        if best is None or a>best['area']:best=dict(area=a,y=[float(y0),float(y1)],xb=xb,xf=xf)
    if best is None:note['why']='no lowered door';return None
    y0,y1=best['y'];mid=(y0+y1)/2;w=y1-y0;Q=P[(abs(P[:,1]-mid)<.33*w)&(P[:,2]>b+.008)&(P[:,2]<b+.125)&(P[:,0]<best['xb']-.03)]
    # Front lip: the plate's own front edge, then down the edge until the seen surface breaks.
    sel=Q[(Q[:,0]>best['xf'])&(Q[:,0]<best['xf']+.05)&(Q[:,2]>b+.040),2]
    if len(sel)<5 or not (Q[:,0]<best['xf']+.03).any():note['why']='no front edge';return None
    top=float(np.median(Q[(Q[:,0]>best['xf'])&(Q[:,0]<best['xf']+.05)&(Q[:,2]>b+.040),2]));near=Q[(Q[:,0]<best['xf']+.03)];z=np.sort(near[near[:,2]<top+.02][:,2])[::-1];lip=z[0]
    for a in z:
        if lip-a>.009 and lip<top+.004:break
        lip=a
    edge=near[(near[:,2]>lip-.001)&(near[:,2]<lip+.015)]
    if len(edge)<5:note['why']='no front edge';return None
    front=float(np.quantile(edge[:,0],.05));bar=near[near[:,2]<lip-.008];r=dict(best,mid=mid,w=w,top=top,lip=float(lip),front=front,bar=None,counter=b)
    if len(bar)>=8 and np.ptp(bar[:,1])>.06:r['bar']=float(np.quantile(bar[:,2],.95));r['barfront']=float(np.quantile(bar[:,0],.05))
    if r['bar']is not None:z=(r['bar']+r['lip'])/2 if r['lip']-r['bar']<.040 else r['lip']-HALF-.006
    else:z=max(b+HALF+.004,r['lip']-HALF-.004)
    r['z']=float(z);note.update({k:(np.round(v,3).tolist()if v is not None else None)for k,v in r.items()});return r
def pose(d,th,tilt,deep,o=(0.,0.),y=0.):
    """Grip site and hand rotation at door angle th. Position turns fully with the door, the hand a little less."""
    hz=d['counter']+.045;t=np.array([d['front']+deep-d['xb'],0.,d['z']-hz]);T=Rot.from_euler('y',th).as_matrix()@t+[d['xb'],0.,hz];R=Rot.from_euler('y',.85*th).as_matrix()@level(tilt,False)
    p=T-TIP*R[:,2];p[1]=d['mid']+y;return p-[*o,0.],R
def run(text,v,send,grab,budget,judge=None):
    j=Job(text,v,send,grab,budget);h=j.h;n=j.note;reason='no lowered door found'
    try:
        h.close=1.;S=j.scene();tries=0;stands=0;been=[];last=None
        for t in range(8):
            info={};n['looks'].append(info);d=door(S,info)
            if d is None:
                if t>=2:break
                h.drive(np.array([-.12,.12*(1 if t==0 else -2)]),'look aside');S=j.scene();continue
            P=S.points()[0];start=min(d['front'],d.get('barfront',9.))-.035
            def goals():
                return[(pose(d,0.,a,start-d['front'],y=y)[0],level(a,False),.15*abs(a-.20)+.6*abs(y))for a in(.20,.10,.32,.45)for y in(0.,.2*d['w'],-.2*d['w'])]
            def tail(o):
                def f(p,R):
                    a=float(np.arcsin(-R[2,2]));y=p[1]+o[1]-d['mid'];W=[]
                    for x in(0.,.35,.7,1.05,1.4,1.6):
                        q,A=pose(d,x,a,.025,o,y);W.append((q,plan.nearest(A,W[-1][1]if W else R)))
                    return W
                return f
            shifts=[(x,y)for x in(0.,-.05,-.10,-.15,-.20,-.30,-.40)for y in(0.,.05,-.05,.10,-.10,.15,-.15,.20,-.20,.25,-.25,.30,-.30)]if stands<4 else[(0.,0.)];best=None
            P=P[~((P[:,0]<d['front']+.02)&(abs(P[:,1]-d['mid'])<d['w']/2+.02)&(P[:,2]<d['top']+.02)&(P[:,2]>d['counter']+.008)&(P[:,0]>start-.03))]
            for o in sorted(shifts,key=np.linalg.norm):
                if any(np.linalg.norm(see.tow(h.s,[*o,0.])-w)<.035 for w in been):continue
                b=j.ways(P,goals(),[o],tail(o),0.,tight=stands>=2)
                if b:best=b;break
            if best is None:reason='no way to the lip';break
            _,o,p,R,way=best;info['plan']=dict(shift=o,goal=p.round(3).tolist(),tilt=round(float(np.arcsin(-R[2,2])),2))
            if np.linalg.norm(o)>.01:
                stands+=1;been.append(see.tow(h.s,[0.,0.,0.]));h.drive(np.array(o),'stand');S=j.scene();continue
            a=float(np.arcsin(-R[2,2]));y=p[1]-d['mid'];tries+=1;h.grip(True,8,'fist');info['reached']=j.move(way,'approach',last=.008)
            q,A=pose(d,0.,a,.025,y=y);A=plan.nearest(A,h.pose()[1]);h.follow(q,A,'under',tol=.008,cap=.012,slack=-20);info['in']=round(float(h.pose()[0][0]+TIP-d['front']),3)
            for th in np.arange(.12,1.21,.12):
                # The hand trails its line by up to 2 cm. Reaching further under the plate as it rises keeps the lip on the finger; the slot stops it.
                q,A=pose(d,th,a,.025+.025*min(1.,th/.36),y=y);A=plan.nearest(A,h.pose()[1]);ok=h.follow(q,A,'lift',tol=.02,rot=.2,cap=.02,slack=-40)
                if not ok and th>.9:break
            info['end']=h.pose()[0].round(3).tolist();info['raised']=round(float(th),2);reason='door not closed'
            # The door stays where it is let go. Out of the slot along the finger, back, and then the last part from the front.
            q,A=h.pose();h.follow(q-.045*A[:,2],A,'out',tol=.012,rot=.2,slack=-20)
            # A door that slipped off the finger lies down again: nothing to push shut, take it up once more.
            if tries<3 and h.budget-h.n>170:
                S=j.scene();fell={};info['fell']=door(S,fell)is not None
                if info['fell']:h.home();S=j.scene();continue
            hz=d['counter']+.045;r=d['xb']-d['front'];yy=h.pose()[0][1];first=True
            for k in(.6,.85,.35):
                x=d['xb']-r*k*.45-.05;F=lambda t:plan.nearest(level(t,False),h.pose()[1])
                if first:p,_=h.pose();h.follow(np.array([min(p[0],d['xb']-.8*r)-.05,yy,p[2]]),F(.8),'clear',tol=.02,rot=.2,slack=-20)
                h.follow(np.array([x-.05,yy,hz+k*r+.01]),F(.3),'in front',tol=.015,rot=.12,slack=-10)
                h.follow(np.array([d['xb']+.02,yy,hz+k*r]),F(.3),'shut',tol=.006,cap=.02,slack=-30);j.push(np.array([d['xb']+.05,yy,hz+k*r]),F(.3),'press',10);first=False
                p=h.pose()[0];info.setdefault('shut',[]).append(p.round(3).tolist());h.follow(np.array([x-.06,yy,p[2]]),F(.3),'leave',tol=.02,rot=.2,slack=-20)
            h.home();S=j.scene()
            if tries>=3:break
    except(Stop,Done)as e:reason=str(e)
    return dict(n,reason=reason,steps=h.n)
