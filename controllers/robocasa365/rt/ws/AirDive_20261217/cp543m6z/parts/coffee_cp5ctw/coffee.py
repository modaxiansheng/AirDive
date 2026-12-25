"""Press the start button of the coffee machine. A machine is a tall narrow thing on the counter; its start button is a small round or square patch
of about 2 cm, flat on the front of the upper part. Which patch it is cannot always be told from a picture, so the likely ones are pressed in turn:
closed fingers, straight against the front, then well back, where a success would show. Uses the approach planning of knob.py."""
import re
import numpy as np
from scipy import ndimage as nd
import see,knob,arm,plan
from scipy.spatial.transform import Rotation as Rot
from pick import Stop,Done
def accepts(text):
    t=knob.norm(text);b=r'(?:the )?(?:start|power|brew) button';m=r'(?: (?:of|on) (?:the )?coffee (?:machine|maker))'
    return bool(re.fullmatch(r'(?:please )?(?:press|push|hit) '+b+m,t)or re.fullmatch(r'(?:please )?(?:start|turn on|switch on) (?:the )?coffee (?:machine|maker)(?: by pressing '+b+')?',t))
def machines(S,note=None):
    """Things that stand .24 to .44 m high on the counter, with their front (nearest upright face)."""
    P,C,U=S.points();b=see.counter(P,U);out=[]
    if b is None:return out
    k=(P[:,2]>b+.10)&(P[:,2]<b+.46)&(abs(P[:,1])<1.1)&(P[:,0]>.15)&(P[:,0]<.93);Q=P[k];c=.02
    if len(Q)<50:return out
    e=np.arange(.45,.94,.01);g=np.histogram(Q[:,0],e)[0];w=[t for t in range(len(g))if g[t]>.05*len(Q)and np.ptp(np.quantile(Q[(Q[:,0]>e[t])&(Q[:,0]<e[t+1]),1],[.03,.97]))>.55]
    if w:Q=Q[Q[:,0]<e[max(w)]-.012]          # the back wall behind the counter joins everything that stands against it
    if len(Q)<50:return out
    i=((Q[:,0]-.15)/c).astype(int);j=((Q[:,1]+1.1)/c).astype(int);m=np.zeros((51,111),int);np.add.at(m,(i,j),1);lab,n=nd.label(m>=3,np.ones((3,3)))
    for t in range(1,n+1):
        q=Q[lab[i,j]==t]
        if len(q)<150:continue
        top=float(np.quantile(q[:,2],.985));lo,hi=np.quantile(q[:,1],[.01,.99]);h=top-b
        if not .24<h<.44 or not .07<hi-lo<.46:continue
        up=q[q[:,2]>b+.45*h];x=float(np.quantile(up[:,0],.06));f=up[up[:,0]<x+.03]
        out.append(dict(front=x,y0=float(lo),y1=float(hi),top=top,base=float(b),n=len(q),c=np.array([x,(lo+hi)/2,b+.72*h]),face=len(f),pts=q))
    out.sort(key=lambda a:abs(a['top']-b-.34)*4+.5*abs(a['c'][1])-min(1.,a['n']/4000))
    if note is not None:note['machines']=[[round(a['front'],3),round(a['y0'],3),round(a['y1'],3),round(a['top']-b,3),a['n']]for a in out]
    return out
def spots(v,box):
    """Button-like patches in a close picture. box: ranges of x, y, z of the machine front in the base frame. Best first, with centre and face normal."""
    P=see.cloud(v);rgb=v['rgb'].astype(float);H=see.tob(v,v['hand']);D=np.linalg.norm(P-H,axis=-1);inb=np.isfinite(P).all(-1)
    for a in range(3):inb&=(P[...,a]>box[a][0])&(P[...,a]<box[a][1])
    if inb.sum()<200:return[]
    K=float(v['K'][0,0])if'K'in v else 166.8;Z=np.where(inb,D,np.nan);L=rgb.mean(-1);R=np.where(inb,P[...,0],np.nan);med=nd.median_filter(np.where(inb,P[...,0],9.),41)
    chan=[L,-L,rgb[...,0]-rgb[...,2],rgb[...,2]-rgb[...,0],rgb[...,1]-(rgb[...,0]+rgb[...,2])/2,np.where(inb,(med-P[...,0])*2e4,0.),np.where(inb,(P[...,0]-med)*2e4,0.)];cand=[]
    for ci,c in enumerate(chan):
        c=np.where(inb,c,np.nan);lo,hi=np.nanpercentile(c,[1,99.7])
        if hi-lo<8:continue
        for th in np.linspace(lo+4,hi-2,14):
            lab,n=nd.label(np.nan_to_num(c,nan=-1e9)>th)
            for t,sl in enumerate(nd.find_objects(lab),1):
                h,w=sl[0].stop-sl[0].start,sl[1].stop-sl[1].start
                if min(h,w)<5 or max(h,w)>50 or max(h,w)/min(h,w)>1.9:continue
                m=nd.binary_fill_holes(lab[sl]==t);d=float(np.nanmedian(Z[sl][m]));s=np.sqrt(m.sum()*4/np.pi)*d/K                      # diameter of a disc of this area
                i,j=np.nonzero(m);e2=np.linalg.eigvalsh(np.cov(np.c_[i,j].T)+np.eye(2)/12);full=float(m.sum()/(4*np.pi*np.sqrt(e2[0]*e2[1])))      # 1 for a disc, .95 for a square at any angle
                if not .011<s<.034 or e2[1]/e2[0]>2.6 or full<.86:continue
                ring=nd.binary_dilation(np.pad(m,4),iterations=3)&~nd.binary_dilation(np.pad(m,4),iterations=1);a,b=np.nonzero(ring);a+=sl[0].start-4;b+=sl[1].start-4;k=(a>=0)&(b>=0)&(a<L.shape[0])&(b<L.shape[1]);a,b=a[k],b[k]
                if inb[a,b].mean()<.8:continue
                q=P[a,b];i,j=np.nonzero(m);p=np.nanmedian(P[i+sl[0].start,j+sl[1].start],0);e,V=np.linalg.eigh(np.cov(q[np.isfinite(q).all(1)].T));nn=V[:,0]*np.sign(-V[0,0]or 1.);nn=np.array([-1.,0,0])if nn[0]<-.90 else nn      # fronts stand square to the counter
                if np.sqrt(e[0])>.004 or nn[0]>-.6:continue                      # the surroundings are one flat front
                step=float(np.nanmedian(c[sl][m])-np.nanmedian(c[a,b]));out=float((np.nanmedian(q,0)-p)@-nn)
                if abs(out)>.012:continue
                cand.append(dict(p=p,n=nn,size=float(s),fill=full,step=step,out=out,ch=ci,uv=(float(j.mean()+sl[1].start),float(i.mean()+sl[0].start))))
    keep=[]
    for x in cand:                                   # the same patch at several thresholds and channels: stability counts
        y=next((y for y in keep if np.linalg.norm(y['p']-x['p'])<.007),None)
        if y is None:keep.append(dict(x,votes=1,chs={x['ch']}))
        else:
            y['votes']+=1;y['chs'].add(x['ch'])
            if x['fill']>y['fill']:y.update({k:x[k]for k in('p','n','size','fill','step','out','uv')})
    for y in keep:
        twin=any(z is not y and abs(z['size']/y['size']-1)<.2 and .035<np.linalg.norm(z['p']-y['p'])<.18 and min(abs(z['p'][1]-y['p'][1]),abs(z['p'][2]-y['p'][2]))<.004 for z in keep)
        y['score']=min(y['votes'],14)/7+.5*len(y['chs'])/3+(.8 if twin else 0)-6*max(0,.97-y['fill'])-40*max(0,abs(y['size']-.018)-.005)+(.6 if y['out']>.0006 else 0)
    return sorted(keep,key=lambda y:-y['score'])
def rings(v,box):
    """Round outlines of 13 to 30 mm on the flat front, whatever their colour: many buttons are only a thin ring with a sign in it."""
    P=see.cloud(v);H=see.tob(v,v['hand']);ok=np.isfinite(P).all(-1)
    for a in range(3):ok&=(P[...,a]>box[a][0])&(P[...,a]<box[a][1])
    x=P[...,0][ok]
    if len(x)<400:return[]
    out=[];T=v['T'];K=v['K'];L=nd.gaussian_filter(v['rgb'].astype(float).mean(-1),.6);b=np.arange(x.min(),x.max()+.004,.004);h=np.histogram(x,b)[0];s=.001
    ys=np.arange(box[1][0],box[1][1],s);zs=np.arange(box[2][0],box[2][1],s);Y,Z=np.meshgrid(ys,zs,indexing='ij')
    faces=[]
    for i in np.argsort(-h)[:8]:                                    # large upright faces, the nearest ones
        if h[i]>.04*len(x)and all(abs(b[i]-b[j])>.009 for j in faces):faces.append(i)
    near=min(b[i]for i in faces)if faces else 0
    for i in sorted(faces,key=lambda i:-h[i]):
        if b[i]>near+.065:continue
        x0=float(np.median(x[(x>b[i]-.003)&(x<b[i+1]+.003)]));W=see.tow(v,np.c_[np.full(Y.size,x0),Y.ravel(),Z.ravel()]);c=(W-T[:3,3])@T[:3,:3];uv=c@K.T;uv=uv[:,:2]/uv[:,2:];lim=np.array(L.shape[::-1])-2
        ins=((uv>1)&(uv<lim)&(c[:,2:]>.03)).all(1);G=nd.map_coordinates(L,[uv[:,1],uv[:,0]],order=1,mode='nearest').reshape(Y.shape);D=nd.map_coordinates(np.where(np.isfinite(P[...,0]),P[...,0],9.),[uv[:,1],uv[:,0]],order=0,mode='nearest').reshape(Y.shape);flat=ins.reshape(Y.shape)&(abs(D-x0)<.007)
        G=nd.gaussian_filter(G,.8);g0,g1=np.gradient(G);g0[~flat]=0;g1[~flat]=0;A=np.linspace(0,2*np.pi,24,endpoint=False);dirt=nd.uniform_filter(np.hypot(g0,g1),45)
        for r in range(7,16):
            q=np.stack([abs(nd.shift(g0,(-r*np.cos(a),-r*np.sin(a)),order=1)*np.cos(a)+nd.shift(g1,(-r*np.cos(a),-r*np.sin(a)),order=1)*np.sin(a))for a in A]);S=np.quantile(q,.22,axis=0)/(.35+.8*dirt)
            S[~flat]=0
            for _ in range(6):
                m=np.unravel_index(S.argmax(),S.shape)
                if S[m]<1.:break
                out.append((float(S[m]),r,np.array([x0,ys[m[0]],zs[m[1]]])));S[max(0,m[0]-9):m[0]+10,max(0,m[1]-9):m[1]+10]=0
    out.sort(key=lambda t:-t[0]);keep=[]
    for w,r,p in out:
        if all(np.linalg.norm(p-k['p'])>.012 for k in keep):keep.append(dict(p=p,n=np.array([-1.,0,0]),size=2*r*.001,w=w))
    for k in keep:
        k['twin']=max((q['w']for q in keep if q is not k and abs(q['size']-k['size'])<.0045 and abs(q['p'][0]-k['p'][0])<.012 and .030<np.linalg.norm(q['p']-k['p'])<.17 and min(abs(q['p'][1:]-k['p'][1:]))<.0045),default=0.)
        k['score']=min(k['w'],2.5)+.9*min(k['twin'],2.)-60*max(0.,abs(k['size']-.019)-.004)
    return sorted(keep,key=lambda k:-k['score'])
def candidates(v,box):
    """Rings and plain patches together, best first."""
    R=rings(v,box);S=spots(v,box)
    for k in R:
        near=[s for s in S if np.linalg.norm(s['p']-k['p'])<.009];k['spot']=max([s['score']for s in near],default=0.);k['score']+=.5*min(3.,max(0.,k['spot']))
    for s in S:
        if s['score']>1.4 and all(np.linalg.norm(s['p']-k['p'])>.009 for k in R):R.append(dict(s,score=.6*s['score']))
    return sorted(R,key=lambda k:-k['score'])
class Press(knob.Knob):
    far=.22;fronts=(.46,.52,.58,.64,.70);nearer=.08
    def arc(self,q,p,B,a0,goal):return goal,q          # nothing has to be turned here
    def stand(self,p,n,span,first):
        """Small base shifts from which the button can be looked at and pressed, with the arm clear of an open door on the whole way."""
        h=self.h;z0=h.s['base'][2];B=self.B(n);out=[];P=plan.Router(self.S.points()[0],z0,h.q).P;b0=see.tob(h.s,self.base0)
        free=lambda d:all(plan.body(P-np.r_[d+e,0.],h.q,z0)<=2 for e in(np.zeros(2),np.array([0,.04]),np.array([0,-.04])))
        for dx in(0.,-.06,-.12,-.18,-.24,.05):
            for dy in(0.,.06,-.06,.12,-.12,.20,-.20,.28,-.28,.36,-.36):
                off=np.array([dx,dy]);t=p-np.r_[off,0.]
                if off[0]-b0[0]>self.nearer or not .36<t[0]<.80 or abs(t[1])>.42:continue
                if not all(free(off*f)for f in(.34,.67,1.)):continue
                best=None
                for a in np.arange(-135,181,45.)*np.pi/180:
                    R=B@Rot.from_euler('z',a).as_matrix();l=self.margin(arm.START,t,n,R)
                    if l>.10 and(best is None or l>best[0]+.05):best=(l,a)
                if best:out.append((-.7*np.linalg.norm(off)+2.*min(best[0],.40),off,(6.,best[1])))
        out.sort(key=lambda x:-x[0]);return out
    def margin(self,q,p,n,R):
        """Smallest distance to a joint limit from the look to the press, -1 when a pose is not reached."""
        z0=self.h.s['base'][2];m=9.
        for d in(self.far,.12,.06,-.004):
            q,e,r,l=arm.solve(q,p+n*(d+.0093)-[0,0,z0],R,n=70 if d>.2 else 35)
            if e>.004 or r>.03:return -1.
            m=min(m,l)
        return m
    def roll(self,q):
        """Hand roll for a press: away from joint limits, and with nothing standing out of the front (dial, spout, tray) where the hand comes to be."""
        h=self.h;B=self.B(q['n']);M=B.T@h.pose()[1];now=np.arctan2(M[1,0],M[0,0]);best=None
        for d in np.arange(-3,4)*np.pi/6:
            R=B@Rot.from_euler('z',now+d).as_matrix();l=self.margin(h.q,q['p'],q['n'],R)
            if l<.03:continue
            c=plan.touching(self.close_cloud,q['p']+q['n']*(.0093+.004),R,0.,.0,.004);k=1.5*min(l,.30)-.02*min(c[0],40)-.004*min(c[1]+c[2],60)-.08*abs(d)
            if best is None or k>best[0]:best=(k,now+d,l,c)
        return best
    def push(self,q):
        """Closed fingers straight against the patch, then back. Returns how far the hand got, in mm past first touch."""
        h=self.h;B=self.B(q['n']);n=q['n'];p=q['p']+n*.0093;a=q['roll']
        R=B@Rot.from_euler('z',a).as_matrix();h.close=1.;h.follow(p+n*.09,R,'face button',tol=.004,rot=.06);h.follow(p+n*.03,R,'line up',tol=.0025,rot=.05,cap=.012,slack=30);h.follow(p-n*.010,R,'press',tol=.002,rot=.08,cap=.007,slack=14)
        d=float((p-h.pose()[0])@n);x,_=h.pose();h.follow(x+n*.05,R,'let go',tol=.012,rot=.2,cap=.03);h.follow(x+n*self.far,R,'back',tol=.015,rot=.2);return 1000*d
    def press_all(self,judge=None,limit=5):
        h=self.h;r=self.rep;note={};r['find']=note;self.scene(self.v);ms=machines(self.S,note)
        if not ms:
            h.travel(np.array([-.18,0.]),'step back');self.scene();ms=machines(self.S,note)
            if not ms:return'no coffee machine seen'
        if judge is not None and len(ms)>1:
            import enclose
            s=[enclose.ask(self.S,dict(m,pts=m['pts']),'coffee machine',judge)for m in ms[:4]];note['asked']=s;ms=[m for _,m in sorted(zip([-9 if x is None else x for x in s],ms),key=lambda t:-t[0])]
        m=ms[0];W=see.tow(h.s,m['c']);n=np.array([-1.,0,0]);far=[see.tow(h.s,np.array([m['front'],y,m['base']]))for y in(m['y0'],m['y1'])];c=m['c'].copy();self.W=[W]
        b,notes=self.reach(c,n)
        for k,back in enumerate((-.14,-.12)):          # doors or walls leave no free shift from here: straight back first, then beside
            if b is not None:break
            h.travel(np.array([back,float(np.clip(c[1],-.20,.20))if k else 0.]),'step back');self.scene();c=see.tob(h.s,W);b,notes=self.reach(c,n)
        if b is None:r['blocked']=notes[-10:];return'no way to the machine front'
        _,off,way,a,room=b;r['stands']=[off.round(3).tolist(),round(float(a),2)]
        if np.linalg.norm(off)>.02:
            h.travel(off,'base to machine');self.scene();b,notes=self.reach(see.tob(h.s,W),n)
            if b is None:r['blocked']=notes[-10:];return'no way after the base move'
            _,off,way,a,room=b
            if np.linalg.norm(off)>.03:h.travel(off,'base again')
        h.close=1.;e=self.move(way,'to machine')
        if e>.03:return'stopped before the machine'
        done=[];pressed=0;moved=0
        for look in range(5):
            v=self.shot('wrist','face%d'%look);ys=[see.tob(h.s,w)[1]for w in far];x=see.tob(h.s,W)[0];ss=candidates(v,((x-.12,x+.16),(min(ys)-.02,max(ys)+.02),(m['base']+.14,m['top']+.02)))
            r['looks'].append(dict(spots=[dict(p=s['p'],size_mm=round(1000*s['size'],1),score=round(s['score'],2),ring=round(float(s.get('w',0)),2),twin=round(float(s.get('twin',0)),2))for s in ss[:8]]))
            P=see.cloud(v).reshape(-1,3);L=(P-see.tob(v,v['hand']))@see.handrot(v);self.close_cloud=P[np.isfinite(P).all(1)&(L[:,2]>.03)]
            left=[s for s in ss if all(np.linalg.norm(see.tow(h.s,s['p'])-d)>.012 for d in done)]
            if not left:break
            for s in left[:2]:
                if pressed>=limit:break
                o=self.roll(s)
                if o is None or o[2]<.09:                          # the arm would run into a joint limit: another place for the base, then look again
                    if moved<2:
                        g=[x for x in self.stand(s['p'],n,None,None)if np.linalg.norm(x[1])>.03]
                        if g:moved+=1;r['stands'].append(('for the button',g[0][1].round(3).tolist()));h.travel(g[0][1],'base for button');self.scene();break
                    if o is None:done.append(see.tow(h.s,s['p']));continue
                s['roll']=o[1]
                d=self.push(s);pressed+=1;done.append(see.tow(h.s,s['p']));r['turns'].append(dict(press=s['p'],roll=o[1],margin=o[2],crowd=o[3],past_mm=round(d,1)))
        p,R=h.pose();h.follow(np.array([max(.30,p[0]-.12),p[1],p[2]]),R,'clear',tol=.02,rot=.2);return'pressed %d'%pressed
def run(text,v,send,grab,budget,judge=None):
    if not accepts(text):return dict(reason='unsupported instruction')
    s=Press(text,v,send,grab,budget)
    try:s.rep['reason']=s.press_all(judge)
    except Done:s.rep['reason']='native end'
    except Stop as e:s.rep['reason']='stopped: '+str(e)
    s.rep['steps_used']=s.h.n;return s.rep
