"""Camera-only fallback. Local motions are bounded in the last confirmed camera frame."""
from .pull import *

def observe_again(text,first,original,log,cmd,issue,read,snapshot):
    sign=language(text)
    yes(sign!=0,'no directional reference')
    yes(log['original_refusal']in {'out of range','no support','no unique drawer on requested side','unconfirmed fragment'},'nonvisual refusal')
    ref=rotation(first['quat']);base=first['base'];h0=hand(first)
    def shift(v):return (v['base']-base)@ref
    def common(v):
        yes(norm(ref-rotation(v['quat']))<.042 and abs(shift(v)[2])<.013 and norm(hand(v)-h0)<.043,'hand or base shift')
    clear(first,original)
    x,y,z=cloud(first).reshape(-1,3).T
    rear=(x>-.24)&(x<.10)&(abs(y)<.145)&(z>.018)&(z<.673)
    yes(not rear.any(),'visible rear obstruction')
    facade=(sign*y>.12)&(sign*y<.78)&(z>.59)&(z<.86)&(x>.15)&(x<.55)
    yes(facade.sum()>=100,'unseen requested side')
    log.update(side_support=int(facade.sum()))
    prev=first
    def guarded_standoff(v):
        check=log['new_clearance']={}
        clear(v,check)
        x,y,z=cloud(v).reshape(-1,3).T
        low=(x>-.24)&(x<.10)&(abs(y)<.145)&(z>.018)&(z<.673)
        seen=(x>-.20)&(x<=.02)&(abs(y)<.17)&(z>1.112)&(z<1.195)
        check.update(rear=int(low.sum()),seen=int(seen.sum()))
        yes(check['seen']>0 and check.get('rear_clearance',0)>.030 and not low.any(),'insufficient rear evidence')
    def move(name,delta):
        nonlocal prev
        start=shift(prev)
        dest=start+np.r_[delta,0.]
        farther=name=='standoff'
        if farther:
            yes(-.046<=delta[0]<=-.036 and not delta[1] and -.21<=start[0]<-.18,'invalid incremental retreat')
            guarded_standoff(prev)
        yes((-.250 if farther else -.21)<=dest[0]<=.0 and -.008<=dest[1]*sign<.410,'observation span')
        if name not in ('retreat','standoff'):
            yes(.036<=abs(delta[1])<=.22 and sign*delta[1]>0 and delta[0]==0,'bounded centering')
            x,y,z=cloud(prev).reshape(-1,3).T
            route=(sign*y>.158)&(sign*y<abs(delta[1])+.21)
            low=route&(x<.192)&(x>-.245)&(z>.018)&(z<1.11)
            high=route&(x<.34)&(x>-.050)&(z>=1.11)&(z<1.385)
            yes(not low.any()and not high.any(),'blocked lateral corridor')
        item={'phase':name,'dest':dest};log['stages'].append(item);rest=0
        for j in range(54):
            err=dest-shift(snapshot())
            if norm(err)<.006 or rest:rest+=1;speed=np.zeros(2)
            else:speed=err[:2]/max(.044,norm(err)/(.32 if farther else .52))
            issue(cmd(speed=speed),name)
            now=snapshot();p=shift(now)
            item.update(n=j+1,change=p)
            yes((-.255 if farther else -.228)<p[0]<.017 and min(0,dest[1])-.025<p[1]<max(0,dest[1])+.025,'unstable base')
            if name in ('retreat','standoff'):yes(abs(p[1]-start[1])<.021,'retreat drift')
            else:yes(abs(p[0]-dest[0])<.021 and sign*(p[1]-start[1])>-.012,'side drift')
            common(now)
            if rest>=4:break
        yes(rest>=4 and norm(p-dest)<.015,'base unreached')
        prev=read(name);common(prev)
        d=item['view']={}
        return prev,d
    def side(v,d,expected):
        yes(np.isfinite(cloud(v)).all(),'invalid geometry')
        guess=None if expected is None else expected-shift(v)[0]
        try:bars=candidates(v,d,guess)
        except Stop as exc:
            d['rejected']=str(exc)
            return None
        if expected is not None:
            yes(abs(d['face']+shift(v)[0]-expected)<.007,'changed support')
        T=rotation(v['quat']).T@ref
        options=[]
        for a in bars:
            p=a['anchor']@T+shift(v)
            if sign*p[1]>.040:options.append(a)
        if len(options)!=1 or not options[0]['full']:return None
        return options[0]
    hint=original.get('face')
    v,d=move('retreat',[-.205,0.])
    k=side(v,d,hint)
    bars=original.get('bars',[])
    centered=len(bars)==1 and bars[0]['full'] and abs(bars[0]['anchor'][1])<=.040
    if k is None or abs(k['anchor'][1])>.47:
        if k is None:
            # A partial or missing handle permits inspection, never the arm.
            delta=.185 if centered else .157
        else:
            delta=.210
        if 'face' in d and 'rejected' not in d:hint=d['face']+shift(v)[0]
        v,d=move('inspect',[0.,sign*delta])
        k=side(v,d,hint)
    yes(k is not None,'unresolved after inspection')
    yes(.446<k['anchor'][0]<.562 and .20<abs(k['anchor'][1])<.59,'new range')
    delta=sign*k['anchor'][1]-.263
    if centered and .446<k['anchor'][0]<.470 and .250<abs(k['anchor'][1])<.298:
        yes(len(d['bars'])==2 and all(a['full']for a in d['bars']),'unverified pair')
        center=register(v,first,bars[0],original,{})
        yes(norm(center['anchor']-k['anchor'])>.12,'ambiguous pair')
        dx=max(-.046,-.250-shift(v)[0],k['anchor'][0]-.504)
        last,obs=move('standoff',[dx,0.])
    else:
        yes(.036<=delta<=.22,'no safe final viewpoint')
        last,obs=move('center',[0.,sign*delta])
    verified=register(last,v,k,d,obs)
    T=rotation(last['quat']).T@ref
    other=[a for a in obs['bars']if sign*(a['anchor']@T+shift(last))[1]>.040]
    yes(len(other)==1 and other[0] is verified,'ambiguous final side')
    return last,verified,obs
