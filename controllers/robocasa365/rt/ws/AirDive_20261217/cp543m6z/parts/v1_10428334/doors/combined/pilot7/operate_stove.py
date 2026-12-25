"""Feedback control using calibrated native primary RGB-D and measured robot pose only."""
from dial import *
def act(delta=np.zeros(3),v=np.zeros(3),close=True,power=None):
    return {'action.end_effector_position':np.asarray(delta)/.05,
        'action.end_effector_rotation':np.asarray(v)/max(.5,norm(v)/.34),
        'action.gripper_close':np.array([float(close)]),'action.base_motion':np.array([power or 0.,0.,0.,0.]),
        'action.control_mode':np.array([float(power is not None)])}
def run(text,f,send,grab,budget):
    report=dict(stages=[])
    s=f;remaining=budget
    def step(cmd,name):
        nonlocal remaining,s
        yes(remaining>=1,'no budget')
        done,s=send(cmd,name);remaining-=1
        if done:raise Stop('native terminal')
        yes(np.isfinite(np.r_[hand(s),s['rot'],s['opening']]).all(),'invalid telemetry')
    try:
        t,a,face=detect(text,f,report)
        distance=sweep(f,t,a,face,report)
        yes(budget>=650,'budget')
        h0=hand(f);ref=rotation(f['quat']);drift=0.;coast=0
        for i in range(66):
            if coast or drift>distance-.008:power=0.;coast+=1
            else:power=-float(np.clip((distance-drift)*10,.39,.68))
            step(act(close=s['opening']>.35,power=power),'retreat base')
            d=(s['base']-f['base'])@ref;drift=-d[0]
            report['base_delta']=d
            yes(-.015<drift<distance+.045 and norm(d[1:])<.030 and norm(rotation(s['quat'])-ref)<.05,'unstable base')
            yes(norm(hand(s)-h0)<.045 and not(i>=9 and drift<.012),'no retreat')
            if coast>=5:break
        yes(coast>=5 and abs(drift-distance)<.026,'base short')
        g=grab('panel')
        # Keep the first detection and validate it again after the base motion.
        world=t@ref.T+np.r_[f['base'][:2],0]
        def relative():
            return (world-np.r_[s['base'][:2],0])@rotation(s['quat'])
        target=relative()
        pts=cloud(g).reshape(-1,3)
        diff=pts-target
        hit=(diff[:,0]>-.007)&(diff[:,0]<.008)&(norm(diff[:,1:],axis=1)<.024)
        log=report['check']=dict(pts=int(hit.sum()),target=target)
        yes(hit.sum()>=6,'lost ridge')
        b,ratio=axis(pts[hit]);q=diff[hit];dr=.5*(q.min(0)+q.max(0))
        log.update(theta=b,ratio=ratio,center_error=dr)
        yes(ratio>=1.7 and abs(np.sin(a-b))<.28 and norm(dr)<.009,'ambiguous reassociation')
        # Reject any occupied volume on the descent lane, below the stationary home arm.
        side=pts[(diff[:,0]<-.067)&(diff[:,0]>-.20)&(abs(diff[:,1])<.103)&(diff[:,2]>-.092)&(pts[:,2]<1.21)]
        yes(not len(side),'obstructed approach')
        U=orientation(a);init=s['base'].copy()
        def go(name,offset,angle,n,tol,rad,cap,mode='partial',min_n=0):
            st=dict(phase=name,offset=offset,theta=angle);report['stages'].append(st)
            prev=hand(s);orient_res=np.zeros(3)
            for j in range(n+1):
                h=hand(s);d=relative()+offset-h
                rv=R.from_matrix(orientation(angle)@pose(s).T).as_rotvec()
                gap=norm(d);err=norm(rv);w=float(s['opening'])
                st.update(n=j,mm=gap*1e3,rot_deg=np.rad2deg(err),p=h,width=w)
                yes(norm(s['base']-init)<.008 and norm(rotation(s['quat'])-ref)<.06,'base shift')
                yes(.12<h[0]<.64 and abs(h[1])<.42 and .76<h[2]<1.4,'workspace')
                if offset[0]>-.04:
                    yes(norm(d[1:])<.007 and d[0]>-.003 and err<.168,'misaligned')
                    if mode=='partial':yes((.19<w or (name=='release' and j<7)) and w<.43,'unstable aperture')
                if name=='turn':yes(.04<w<.34,'lost grip evidence')
                if gap<tol and err<rad and j>=min_n:return
                yes(j<n,'unreached '+name)
                vel=1.10*d-.42*(h-prev);prev=h
                if name=='turn' and j>=3:
                    orient_res=.82*orient_res+.53*rv
                    orient_res*=min(1.,.058/max(norm(orient_res),1e-9))
                    rv=rv+orient_res
                step(act(vel*min(1.,cap/max(norm(vel),1e-9)),rv,mode=='closed' or (mode=='partial' and w>.311)),name)
                yes(norm(hand(s)-h)<.019,'unstable hand')
        go('lateral',[-.082,0.,.302],a,93,.010,.072,.032)
        go('descend',[-.080,0.,.054],a,90,.006,.048,.028)
        go('align',[-.059,0.,0.],a,43,.0017,.022,.014)
        go('surround',[0.,0.,0.],a,64,.0010,.018,.006)
        go('pinch',[0.,0.,0.],a,21,.003,.035,.002,'closed',12)
        yes(.04<s['opening']<.33,'no maintained grip')
        for b in np.linspace(a,np.copysign(np.pi/2,a),16)[1:7]:
            go('turn',[0.,0.,0.],b,14,.004,.039,.0018,'closed',3)
        go('release',[0.,0.,0.],b,11,.004,.055,.002,'partial',7)
        go('withdraw',[-.084,0.,0.],b,38,.006,.047,.017)
        go('detached hold',[-.084,0.,0.],b,59,.006,.047,.004,'partial',50)
        after=grab('after')
        import time
        from regrasp import locate
        start=time.perf_counter()
        hold=report['second']={'cursor':budget-remaining}
        try:lead,end=locate(f,g,after,t,a,b,hold)
        finally:hold['read_ms']=1000*(time.perf_counter()-start)
        yes(remaining>=400,'second budget')
        for theta in np.linspace(b,lead,23)[1:]:
            yes(norm(relative()+[-.084,0.,0.]-hand(s))<.009,'unwind drift')
            go('unwind',[-.084,0.,0.],theta,12,.005,.045,.005,'partial',3)
        go('reorient',[-.084,0.,0.],lead,18,.002,.02,.005)
        hold['approach_cursor']=budget-remaining
        go('align again',[-.059,0.,0.],lead,25,.0017,.022,.010)
        go('surround again',[0.,0.,0.],lead,64,.0010,.018,.006)
        go('pinch again',[0.,0.,0.],lead,21,.003,.035,.002,'closed',12)
        yes(.04<s['opening']<.33,'no second grip')
        hold['turn_cursor']=budget-remaining
        for theta in np.linspace(lead,end,13)[1:]:
            go('turn',[0.,0.,0.],theta,14,.004,.039,.0018,'closed',3)
        go('release',[0.,0.,0.],end,11,.004,.055,.002,'partial',7)
        go('withdraw',[-.084,0.,0.],end,38,.006,.047,.017)
        report['end']='completed second rotation'
    except Stop as e:
        report['end']=str(e)
    report['used']=budget-remaining
    return report
