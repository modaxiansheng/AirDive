"""Single finite simulation only. Cannot read contact/fixture labels or native scores."""
from .pull import *
def act(d=np.zeros(3),rv=np.zeros(3),close=True,speed=None):
    return {'action.end_effector_position':np.asarray(d)/.05,
        'action.end_effector_rotation':np.asarray(rv)/max(.5,norm(rv)/.34),
        'action.gripper_close':np.array([float(close)]),
        'action.base_motion':np.r_[np.zeros(2)if speed is None else speed,0.,0.],
        'action.control_mode':np.array([float(speed is not None)])}
def sign_check(text,first,s,k,d):
    sign=language(text)
    ref=rotation(first['quat'])
    def y(a):return (a['anchor']@rotation(s['quat']).T@ref+(s['base']-first['base'])@ref)[1]
    valid=[v for v in d['bars'] if sign and sign*y(v)>.040]
    return len(valid)==1 and valid[0] is k

def run(text,f,send,grab,budget):
    log=dict(stages=[],initial={});s=f;count=0
    def issue(cmd,name):
        nonlocal count,s
        yes(count<budget,'budget')
        done,s=send(cmd,name);count+=1
        yes(not done,'native terminal')
        yes(np.isfinite(np.r_[hand(s),s['rot'],s['opening']]).all(),'invalid telemetry')
    try:
        distance=False
        first=log['initial']
        try:a,dx,dy=propose(text,f,first)
        except Stop as exc:
            yes(budget>=650,'short budget')
            log['original_refusal']=str(exc)
            bars=first.get('bars',[])
            distance=len(bars)==1 and bars[0]['full'] and abs(bars[0]['anchor'][1])<=.040
            if distance:
                from .refine_distance import observe_again
            else:
                from .refine import observe_again
            s,k,d=observe_again(text,f,first,log,act,issue,grab,lambda:s)
        else:
            yes(budget>=650,'short budget')
            base=f['base'];ref=rotation(f['quat']);h0=hand(f)
            path=[('retreat',np.r_[dx,0.,0.])]
            if dy:path.append(('center',np.r_[dx,dy,0.]))
            for phase,dest in path:
                if phase=='center':
                    x,y,z=cloud(s).reshape(-1,3).T
                    route=(np.sign(dy)*y>.158)&(np.sign(dy)*y<abs(dy)+.21)
                    low=route&(x<.192)&(x>-.245)&(z>.018)&(z<1.11)
                    high=route&(x<.34)&(x>-.050)&(z>=1.11)&(z<1.385)
                    log.update(low=int(low.sum()),high=int(high.sum()))
                    yes(not low.any()and not high.any(),'blocked lateral corridor')
                item={'phase':phase,'dest':dest};log['stages'].append(item);rest=0
                for j in range(54):
                    change=(s['base']-base)@ref;err=dest-change
                    if norm(err)<.006 or rest:rest+=1;speed=np.zeros(2)
                    else:speed=err[:2]/max(.044,norm(err)/.52)
                    issue(act(speed=speed),phase)
                    change=(s['base']-base)@ref
                    item.update(n=j+1,change=change)
                    yes(-.228<change[0]<.017 and min(dy,0)-.025<change[1]<max(dy,0)+.025,'unstable base')
                    if phase=='retreat':yes(abs(change[1])<.021,'retreat drift')
                    else:yes(abs(change[0]-dx)<.021,'side drift')
                    yes(norm(ref-rotation(s['quat']))<.042 and abs(change[2])<.013 and norm(hand(s)-h0)<.043,'hand or base shift')
                    if rest>=4:break
                yes(rest>=4 and norm(change-dest)<.015,'base unreached')
                s=grab(phase)
                d=item['view']={}
                k=register(s,f,a,first,d,phase==path[-1][0])
            if len(path)==2 and k is not None and k['full'] and .446<k['anchor'][0]<.475 and .250<abs(k['anchor'][1])<.298:
                yes(.250<abs(k['anchor'][1])<.298 and sign_check(text,f,s,k,d),'ambiguous last anchor')
                # Keep all pre-existing sweep vetoes before the supplemental camera move.
                sweep(s,k,d)
                extra=log['verified_standoff']={}
                clear(s,extra)
                x,y,z=cloud(s).reshape(-1,3).T
                low=(x>-.24)&(x<.10)&(abs(y)<.145)&(z>.018)&(z<.673)
                seen=(x>-.20)&(x<=.02)&(abs(y)<.17)&(z>1.112)&(z<1.195)
                extra.update(rear=int(low.sum()),seen=int(seen.sum()))
                yes(extra['seen']>0 and extra.get('rear_clearance',0)>.030 and not low.any(),'insufficient rear evidence')
                prev=s
                current=(prev['base']-base)@ref
                inc=max(-.046,-.250-current[0],k['anchor'][0]-.504)
                yes(-.046<=inc<=-.036 and -.210<=current[0]<-.18,'standoff not justified')
                dest=current+np.r_[inc,0.,0.]
                yes(-.250<=dest[0]<-.18,'retreat limit')
                item={'phase':'standoff','dest':dest};log['stages'].append(item)
                rest=0
                for j in range(54):
                    change=(s['base']-base)@ref;err=dest-change
                    if norm(err)<.006 or rest:rest+=1;speed=np.zeros(2)
                    else:speed=err[:2]/max(.044,norm(err)/.32)
                    issue(act(speed=speed),'standoff')
                    change=(s['base']-base)@ref
                    item.update(n=j+1,change=change)
                    yes(-.255<change[0]<-.18 and abs(change[1]-dest[1])<.021,'retreat drift')
                    yes(norm(ref-rotation(s['quat']))<.042 and abs(change[2])<.013 and norm(hand(s)-h0)<.043,'hand or base shift')
                    if rest>=4:break
                yes(rest>=4 and norm(change-dest)<.015,'base unreached')
                s=grab('standoff')
                final=item['view']={}
                clear(s,final)
                x,y,z=cloud(s).reshape(-1,3).T
                low=(x>-.24)&(x<.10)&(abs(y)<.145)&(z>.018)&(z<.673)
                final['rear']=int(low.sum())
                yes(not low.any(),'post-move rear obstruction')
                confirmed=register(s,prev,k,d,final)
                original=register(s,f,a,first,{})
                yes(norm(confirmed['anchor']-original['anchor'])<.002 and sign_check(text,f,s,confirmed,final),'changed object')
                k=confirmed;d=final
        yes(k is not None,'no full bar')
        t,limit=sweep(s,k,d);route=d["route"]
        init=s['base'].copy();orient=rotation(s['quat'])
        world=t@orient.T+np.r_[init[:2],0]
        def relative():return (world-np.r_[s['base'][:2],0])@rotation(s['quat'])
        def go(name,offset,n,tol,rad,cap,mode='open',min_n=0):
            st=dict(phase=name,offset=offset);log['stages'].append(st)
            prev=hand(s)
            late=name=='descend' and n==95 and bool(log.get('alternate',{}).get('eligible'))
            recent=[]
            for j in range(n+1+(5 if late else 0)):
                h=hand(s);d=relative()+offset-h
                rv=R.from_matrix(grasp_axes(t)@pose(s).T).as_rotvec()
                gap=norm(d);err=norm(rv);w=float(s['opening'])
                st.update(n=j,mm=gap*1e3,rot_deg=np.rad2deg(err),p=h,width=w)
                yes(norm(s['base']-init)<.008 and norm(rotation(s['quat'])-orient)<.06,'base shift')
                yes(.12<h[0]<.64 and abs(h[1])<.42 and .714<h[2]<1.4,'workspace')
                if name in ('surround','pinch','pull'):
                    yes(norm(d[1:])<.007 and err<.14,'misaligned')
                    if name=='surround':yes(.395<w<.711 and d[0]>-.003,'unsafe aperture')
                    if name=='pull':yes(.045<w<.405 and d[0]>=-.03,'no grip or excess slip')
                damp=(not distance) and 'original_refusal' in log and name in ('align','surround')
                settled=not damp or (j>=2 and abs(h[1]-prev[1])<.0006)
                if gap<tol and err<rad and j>=min_n and settled:return
                recent.append(gap)
                if j>=n:
                    yes(late and j<n+5 and gap<.010 and err<rad and len(recent)>=4
                        and all(a>b for a,b in zip(recent[-4:-1],recent[-3:])), 'unreached '+name)
                    st.setdefault('continued',[]).append(dict(n=j,gaps_mm=np.asarray(recent[-4:])*1000,rot=err))
                vel=1.10*d-.42*(h-prev)
                if damp:
                    rate=h[1]-prev[1]
                    st['last_lateral_speed_mm']=1000*rate
                    vel[1]=1.7*d[1]-5.2*rate
                prev=h
                issue(act(vel*min(1.,cap/max(norm(vel),1e-9)),rv,mode=='closed' or w>.553),name)
                yes(norm(hand(s)-h)<.019,'unstable hand')
        go('lateral',[route[0],0.,.325],95,.010,.072,.031)
        go('descend',[route[1],0.,.054],95,.005,.046,.027)
        go('align',[route[2],0.,0.],43,.0018,.024,.014)
        go('surround',[0.,0.,0.],64,.0010,.018,.006)
        go('pinch',[0.,0.,0.],21,.003,.035,.002,'closed',12)
        yes(.045<s['opening']<.405,'no maintained grip')
        for x in np.linspace(0,limit,17)[1:]:
            go('pull',[x,0.,0.],17,.004,.044,.010,'closed',2)
        ext=d['extension'];log['end']='standoff reached'
        if ext['eligible']:
            # Require stable persistent measured aperture, matched wrist travel
            # and no cross-plane drift before extending in 10 mm increments.
            recent=log['stages'][-4:];reference=np.median([st['width']for st in recent])
            yes(all(st['phase']=='pull' and abs(st['width']-reference)<.022 for st in recent),'unstable hold')
            yes(norm(relative()+[limit,0.,0.]-hand(s))<.005,'unverified stroke')
            ext.update(verified=count,reference=reference)
            for x in np.linspace(limit,ext['terminal'],10)[1:]:
                before=hand(s)
                yes(.045<reference<.405 and abs(reference-float(s['opening']))<.022,'slip')
                go('pull',[x,0.,0.],13,.0037,.042,.007,'closed',2)
                delta=hand(s)-before
                yes(-.016<delta[0]<-.003 and norm(delta[1:])<.004,'stalled stroke')
            log['end']='near standoff reached'
    except Stop as e:log['end']=str(e)
    log['used']=count
    return log
