"""Identify wire rows in the depth map and hook a closed finger behind the uppermost rail."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from depth import cloud,rotation,hand
import roll
norm=np.linalg.norm

def profile(v,r):
    q=cloud(v).reshape(-1,3)
    if not np.isfinite(q).all():return
    x,y,z=q.T
    cabinet=(z>.693)&(z<.86)&(abs(y)<.68)&(x>.266)&(x<.79)
    rows=(z>.516)&(z<.686)&(abs(y)<.68)&(x>.12)&(x<.778)
    h=np.histogram2d(x[rows],z[rows],bins=[np.arange(.12,.79,.007),np.arange(.51,.69,.009)])
    counts,xs,zs=h
    support=counts.copy()
    support[:,1:]+=counts[:,:-1]
    support[1:]+=support[:-1].copy()
    i,k=np.where(support>=36)
    if len(i)<2:return
    peaks=[]
    for index in np.unique(i):
        band=rows&(abs(x-xs[index])<.009)
        if band.sum()<104:continue
        levels=np.unique(zs[k[i==index]])
        if len(levels)<2 or np.ptp(levels)<.044:continue
        strip=band&(abs(z-levels.max())<.012)
        if strip.sum()<43:continue
        left,right=np.quantile(y[strip],[.99,.01])
        d=float(np.median(x[strip]));height=float(np.median(z[strip]))
        rails=band&(z<height-.038)
        if rails.sum()<70 or not .385<left-right<.685 or not .531<height<.688:continue
        if np.std(x[strip])>.0042:continue
        peaks.append((d,height,left,right,int(strip.sum())))
    if r.get('alignment',{}).get('stationary'):
        import align
        result=align.bracket(v,r)
        if not result:return
        a,z0,l,h,n=result
    elif peaks:a,z0,l,h,n=min(peaks)
    else:return
    r.update(face=a,top=z0,left=l,right=h,inliers=n)
    wall=cabinet&(y>h+.046)&(y<l-.046)&(x>a+.036)&(x<a+.183)
    if 'stationary_y' in r:
        pass
    elif wall.sum()<62:
        if 'alignment' not in r:return
        # Some open cabinets have no back wall visible through the front.
        # Check the independently observed wire endpoints in both views.
        old=r['alignment'];bar=old['fragment']
        shift=old['center']['change']
        if abs(a+shift[0]-bar['d'])>.012 or abs(z0-bar['top'])>.009:return
        if not h+.008<bar['near']-shift[1]<l-.008:return
        r['alternate']=True
    else:
        behind=float(np.median(x[wall]));r['body']=behind
        if not .024<behind-a<.155:return
    if not .315<a<.502:return
    pts=q[(x>.085)&(x<.65)&(z>z0-.074)&(z<1.255)]
    palm,fingers=roll.tool()
    xs=np.arange(h+.10,l-.099,.045);first=r.get('stationary_y',float(np.clip(0.,h+.171,l-.171)))
    # The first choice is the old one. Flatter hands keep the wrist away from the counter edge, other places avoid what stands in the way.
    old=(38.,.048,.006)if'stationary_y'in r and first<0 else(32.,.044,.0095)if'stationary_y'in r else(32.,.046,.0085)
    Y=[first]+[float(y)for y in sorted(xs,key=lambda y:abs(y-first))if abs(y)<.292 and .02<abs(y-first)<.20];why=r['why']={}
    for y0 in Y:
        for shape in(old,(28.,.046,.0085),(24.,.046,.0075),(36.,.044,.0085),(41.,.040,.0085),(41.,.032,.0095),(47.,.034,.0100),(53.,.032,.0105)):
            out=hookpath(v,pts,a,z0,y0,*shape,r)
            if not isinstance(out,str):r['shape']=[y0,*shape];return out
            why[out]=why.get(out,0)+1
def hookpath(v,pts,a,z0,y0,tilt,behind_tip,drop,r):
    palm,fingers=roll.tool();axis=np.r_[1.,0.,0.]
    pitch=np.deg2rad(tilt);A=roll.pose(axis,pitch,0.)
    p=np.r_[a+behind_tip,y0,z0-drop]
    # Keep the hand under the countertop with the two fingers closed.
    descent=float(np.clip(a-.061,.23,.342 if tilt<37 else .390))
    anchor=np.r_[descent,y0,1.166]
    high=p-.082*A[:,2]
    low=np.r_[descent,y0,high[2]]
    path=[anchor,low,high,p]
    xwall=pts[(np.abs(pts[:,1]-y0)<.147)&(pts[:,0]>.338)&(pts[:,2]>.835)&(pts[:,2]<.94),0]
    if len(xwall)<29:return 'edge unseen'
    # Distance from wrist at the approach waypoint to the edge of the counter.
    margin=np.quantile(xwall,.003)-(high[0]-.2035*A[0,2])
    r['wrist_margin']=margin
    if margin<.108:return 'wrist margin'
    clearance=[roll.separation(pts,np.vstack([V@A.T+b,V@A.T+c])) for b,c in zip(path,path[1:]) for V in (palm,fingers)]
    zs=np.linspace(anchor[2],low[2],91)
    shoulder=np.r_[0.,0.,v['base'][2]+.333]
    dirs=np.stack([descent+0*zs,y0+0*zs,zs],axis=1)-.2035*A[:,2]-shoulder
    height=dirs@A[:,2]
    radii=np.hypot(height,norm(dirs-height[:,None]*A[:,2],axis=1)-.088)
    r['path']=dict(clearance=clearance,points=path,minimum_radius=radii.min())
    if radii.min()<.242:return 'folded'
    if min(clearance)<.008:return 'clearance %d'%int(np.argmin(clearance))
    if abs(y0)>.292 or not .592<p[2]<.680 or p[0]>.508:return 'box'
    return path,A

def shifted(first,second,r,log):
    """Match the wire pattern on a side still visible around the forearm."""
    face,top,low,high=(r[k] for k in ('face','top','right','left'))
    def stripe(v):
        pts=cloud(v).reshape(-1,3)
        x,y,z=pts.T
        ok=(z<top+.013)&(z>top-.123)&(y>low-.011)&(y<high+.011)
        ok&=(x>face-.115)&(x<face+.015)&(abs(y-hand(second)[1])>.105)
        return pts[ok]
    p,q=map(stripe,(first,second))
    if not np.isfinite(q).all() or len(p)<48 or len(q)<48:return
    # Visible rows need sustained horizontal support and a distinct height.
    p=p[abs(p[:,0]-face)<.008]
    hgrid=np.arange(top-.134,top+.026,.004)
    counts,edges=np.histogram(p[:,2],hgrid)
    p=p[counts[np.searchsorted(edges,p[:,2],side='right')-1]>=5]
    bands=[]
    for group in np.split(p[p[:,2].argsort()],np.nonzero(np.diff(np.sort(p[:,2]))>.010)[0]+1):
        if len(group)<14 or np.ptp(group[:,2])>.017 or np.ptp(group[:,1])<.095:continue
        level=float(np.median(group[:,2]))
        a=q[abs(q[:,2]-level)<.0075]
        if len(a)<13:continue
        h,bins=np.histogram(a[:,0],np.arange(face-.12,face+.026,.004))
        ix=(h[:-1]+h[1:]).argmax()
        lane=a[abs(a[:,0]-bins[ix+1])<.008]
        if len(lane)<13 or len(lane)<.65*len(a) or np.std(lane[:,0])>.004:continue
        sides=[lane[lane[:,1]<hand(second)[1]],lane[lane[:,1]>hand(second)[1]]]
        spans=[np.ptp(v[:,1])if len(v)>=13 else 0. for v in sides]
        if max(spans)<.085:continue
        shift=float(np.median(group[:,0])-np.median(lane[:,0]))
        bands.append([level,shift,len(lane),max(spans)])
    log['bands']=bands
    if len(bands)<3:return
    z,d,_,_=np.asarray(bands).T
    if np.ptp(z)<.060 or abs(z.max()-top)>.009 or np.ptp(d)>.006:return
    if abs(np.median(d)-(r['stages'][3]['p'][0]-hand(second)[0]))>.020:return
    return float(np.median(d))

class Stop(Exception):pass
def run(instruction,v,send,grab,budget):
    if instruction.casefold().strip(' .')=='fully slide the top dishwasher rack in':
        import push
        return push.run(v,send,grab,budget)
    if instruction.casefold().strip(' .')!='fully slide the top dishwasher rack out':return dict(reason='unknown instruction')
    r={'stages':[]}
    proposal=profile(v,r)
    if not proposal:
        import align
        state={'expect':r.get('face')}
        f=align.center(v,send,grab,state)
        r={'stages':[],'before':r,'alignment':state}
        if f is None:return dict(r,reason='insufficient room to center')
        v=f
        proposal=profile(v,r)
    if not proposal:return dict(r,reason='unverified upper rail')
    path,M=proposal
    s=v;pose=R.from_matrix(M)
    def servo(stage,g,limit,tol,cap,angle):
        nonlocal s
        log=dict(stage=stage,goal=g);r['stages'].append(log)
        hist=[]
        for j in range(limit+1):
            p=hand(s);err=g-p;d=norm(err)
            rot=R.from_quat(s['rot'])*R.from_euler('z',-np.pi/2)
            rv=(pose*rot.inv()).as_rotvec()
            th=norm(rv);gap=s['opening']*.08
            log.update(n=j,p=p,d=d,th=th,gap=gap)
            if not (.099<p[0]<.542 and abs(p[1])<.345 and .566<p[2]<1.353):raise Stop('hand envelope')
            if norm((s['base']-v['base'])[:2])>.025 or norm(rotation(s['quat'])-rotation(v['quat']))>.063:raise Stop('mobile drift')
            if stage!='position' and gap>.004:raise Stop('fingers separate')
            if d<tol and th<angle and gap<.003:return
            # A point under the hook can move while the wrist settles. Test
            # against the observed lip instead of driving into it at a stall.
            if stage=='catch' and j>=14 and d<.009 and th<.053 and gap<.003:
                if .029<p[0]-r['face']<.055 and .008<r['top']-p[2]<.019 and abs(g[1]-p[1])<.005:
                    log['lip_aligned']=True
                    return
            if j==limit:raise Stop('unreached '+stage)
            hist.append(d+.055*th)
            if j>=22 and min(hist[-6:])>min(hist[-16:-6])-.001:raise Stop('stalled '+stage)
            cmd={'action.end_effector_position':err/max(.048,d/cap),'action.end_effector_rotation':rv/max(.255 if stage in ("catch","engage")else .41,th/.38),
                 'action.gripper_close':np.ones(1),'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)}
            terminal,s=send(cmd,stage)
            if terminal:raise Stop('native end')
    try:
        for g,name,n,tol,speed,eps in zip(path,['position','down','under','catch'],[50,105,63,58],[.019,.010,.005,.004],[.77,.64,.60,.20],[.09,.075,.043,.034]):
            servo(name,g,n,tol,speed,eps)
        target=hand(s).copy()
        for offset in np.arange(.012,.084,.012):
            servo('engage',target-np.r_[offset,0.,0.],18,.007,.19,.056)
        w=grab('engaged')
        q={};r['later']=q
        travel=shifted(v,w,r,q);q['travel']=travel
        if travel is None or not .010<travel<.13:raise Stop('no evidence of travel')
        # The same gripper pose is carried straight back by the mobile base.
        ref=hand(s);F=rotation(v['quat']);r['follow']=[];r['speed']=[]
        power=.228
        for i in range(193):
            drift=(s['base']-v['base'])@F
            if -drift[0]>.428:raise Stop('pull distance')
            if abs(drift[1])>.024 or norm(rotation(s['quat'])-F)>.06 or norm(hand(s)-ref)>.027 or s['opening']*.08>.004:raise Stop('movement guard')
            # Use measured base translation to track 3 mm per step. The same
            # normalized command can leave a mobile base nearly stationary.
            if i>=5:
                rate=(r['follow'][-5][0]-drift[0])/5
                if rate>.014 or rate<-.002:raise Stop('unsteady base')
                if i%4==1:
                    power=float(np.clip(power+np.clip(11*(.003-rate),-.040,.035),.18,.51))
                if power>=.5 and rate<.00016:raise Stop('blocked base')
            r['speed'].append(power)
            r['follow'].append(drift)
            cmd={'action.end_effector_position':np.zeros(3),'action.end_effector_rotation':np.zeros(3),
                 'action.gripper_close':np.ones(1),'action.control_mode':np.ones(1),'action.base_motion':np.r_[-power,0.,0.,0.]}
            done,s=send(cmd,'draw')
            if done:raise Stop('native end')
        raise Stop('pull budget')
    except Stop as e:
        r['reason']=str(e)
        return r
