"""Push an extended upper rack home with the closed finger tips. One fixed hand pose, tilted forward, from above the rack to the
end of the stroke, checked joint by joint against the measured scene. Feedback execution through hand.Hand."""
import numpy as np
import arm,see,plan
from hand import Hand,Stop,Done,look
from depth import cloud
def face(v,fragment,moved,note):
    """Upper front rail in the present view: a long level line with wires below it, where the first view predicts it."""
    x,y,z=cloud(v).reshape(-1,3).T;d=fragment['d']-moved[0];top=fragment['top']
    k=(abs(x-d)<.014)&(abs(z-top)<.012)&(abs(y)<.72)
    if k.sum()<24:return
    h=float(np.median(z[k]));f=float(np.median(x[k]));k&=(abs(z-h)<.007)&(abs(x-f)<.008)
    if k.sum()<24 or np.ptp(np.quantile(y[k],[.01,.99]))<.14:return
    lo,hi=np.quantile(y[k],[.01,.99]);c=(z>.88)&(z<.945)&(x>f-.4)&(x<1.)&(y>lo-.05)&(y<hi+.05)
    note.update(face=f,top=h,range=[float(lo),float(hi)],pixels=int(k.sum()),lip=float(np.quantile(x[c],.01))if c.sum()>60 else None);return f,h,float(lo),float(hi)
def tilted(t,ref):
    z=np.array([np.sin(t),0,-np.cos(t)]);x=np.array([0.,1.,0.]);R=np.stack((x,np.cross(z,x),z),1);return plan.nearest(R,ref)
def route(P,f,top,lo,hi,z0,q,p0,R0,note,work=120000,trace=None):
    """Longest stroke first, then the tilt, then the place along the rail."""
    # The rack yields. Everything else that was seen stays an obstacle.
    rack=(P[:,0]>f-.014)&(P[:,2]<top+.035)&(P[:,2]>top-.22)&(P[:,1]>lo-.08)&(P[:,1]<hi+.08)
    r=plan.Router(P[~rack],z0,q);r.limit=arm.WORK[0]+work;mid=.5*(lo+hi);Y=[y for y in np.arange(lo+.05,hi-.049,.06)if abs(y)<.34]or[float(np.clip(mid,-.3,.3))]
    why={};best=None;ramp=lambda t,u,n:t+(u-t)*float(np.clip((n-.04)/.12,0,1))      # the hand lies down while it moves in: steep over the open door, flat under the worktop
    try:
        for y in sorted(Y,key=lambda y:abs(y-mid)+abs(y)):
            for t in np.deg2rad((74,66,58,48,38)):
                for flip in(np.eye(3),np.diag([-1.,-1.,1.])):
                    R=tilted(t,R0)@flip
                    tip=np.array([np.sin(t)*.0093+np.cos(t)*.0106,0,-np.cos(t)*.0093])     # foremost and lowest finger points from the grip site
                    low=np.array([f-.030-tip[0],y,top-.006-tip[2]*.5]);high=low.copy();high[2]=1.17;s=[]
                    a=r.leg(q,p0,R0,high,R,0.)
                    if a[0]is None:
                        back=np.array([.27,p0[1],1.30]);a=r.leg(q,p0,R0,back,R0,0.);
                        if a[0]is not None:a=r.leg(a[0],back,R0,high,R,0.);s=[(back,R0)]
                    if a[0]is None:k=('high',a[1]);why[k]=why.get(k,0)+1;continue
                    b=r.leg(a[0],high,R,low,R,0.)
                    if trace is not None:trace.append((round(float(y),3),round(float(np.rad2deg(t))),a[1:],b[1:]))
                    if b[0]is None:k=('down',b[1]);why[k]=why.get(k,0)+1;continue
                    for u in np.deg2rad((82,76,70)):
                        if u<t:continue
                        qq=b[0];x=low[0];n=0.;A=R;Z=low[2];W=[];turn=lambda n:tilted(ramp(t,u,n),R)
                        while n<.30:
                            B=turn(n+.015);c=r.leg(qq,np.array([x,y,Z]),A,np.array([x+.015,y,Z]),B,0.,near=False)
                            if c[0]is None:break
                            qq=c[0];x+=.015;n+=.015;A=B;W.append((np.array([x,y,Z]),B))
                        k=('push',c[1]if n<.30 else'full');why[k]=why.get(k,0)+1;o=dict(stroke=n-.030,tilt=[float(np.rad2deg(t)),float(np.rad2deg(u))],y=float(y),R=R,way=s+[(high,R)],low=low,push=W)
                        if best is None or o['stroke']>best['stroke']+.010:best=o
                    if best['stroke']>=.265:raise StopIteration
    except(StopIteration,plan.Exhausted)as e:note['ended']=type(e).__name__
    note['why']={' '.join(k):n for k,n in why.items()}
    if best:note['route']=dict(stroke=round(best['stroke'],3),tilt=best['tilt'],y=round(best['y'],3),low=best['low'].round(3).tolist(),end=best['push'][-1][0].round(3).tolist())
    return best if best and best['stroke']>=.10 else None
def run(v,send,grab,budget):
    import align
    log=[];note={};r=dict(log=log,tries=[note]);n=[0]
    def count(c,s):
        n[0]+=1
        if n[0]>budget:raise Stop('budget')
        return send(c,s)
    named=lambda name:grab(name,camera='right'if name.startswith('right')else'left')
    try:
        a=note['align']={};w=align.center(v,count,named,a,extended=True)
        if w is None:raise Stop('no verified recentering')
        g=face(w,a['fragment'],a.get('center',a['retreat'])['change'],note)
        if g is None:raise Stop('rail not confirmed')
        f,top,lo,hi=g;h=Hand(w,send,budget-n[0],log);h.close=1.;S=see.Scene();S.add(w,h.q,'left')
        for c,x in look(grab,'rackview',('right','wrist')):S.add(x,h.q,c)
        P=S.points()[0];p,R=h.pose();b=route(P,f,top,lo,hi,w['base'][2],h.q,p,R,note)
        if b is None:raise Stop('no clear stroke')
        for x,A in b['way']:h.follow(x,A,'above',tol=.02,rot=.08,cap=.04)
        if not h.follow(b['low'],b['R'],'down',tol=.010,rot=.06,cap=.035):raise Stop('did not get down')
        y,z=b['low'][1:];W=b['push']
        for k in range(3):
            p=h.pose()[0];todo=[w for w in W if w[0][0]>p[0]+.012]or W[-1:];ok=True
            for i,(x,A)in enumerate(todo):
                last=i==len(todo)-1
                if not last and i%2:continue
                if not h.follow(x,A,'push',tol=.008 if last else .022,rot=.10 if last else .20,cap=.020,slack=40 if last else 24):ok=False;break
            p,A=h.pose();note.setdefault('push',[]).append(p.round(4).tolist())
            if k==2:break
            # Not home yet: back off a little, go to rail height again, and push once more.
            h.follow(np.array([p[0]-.045,y,z]),A,'back',tol=.012,cap=.03,slack=8)
        raise Stop('end of stroke')
    except Stop as e:return dict(r,reason=str(e),steps=n[0])
    except Done:return dict(r,reason='native end',steps=n[0])
