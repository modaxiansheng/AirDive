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
    alternate=False
    def move(name,delta):
        nonlocal prev
        start=shift(prev)
        dest=start+np.r_[delta,0.]
        farther=name=='standoff'
        if farther:
            yes(-.046<=delta[0]<=-.036 and not delta[1] and -.210<=start[0]<-.18,'secondary retreat')
        yes((-.250 if farther else -.21)<=dest[0]<=.0 and -.008<=dest[1]*sign<.410,'observation span')
        if name not in ('retreat','standoff'):
            direction=np.sign(delta[1])
            back=direction!=sign
            yes(.036<=abs(delta[1])<=.22 and delta[0]==0,'bounded centering')
            if back:yes(name=='center' and abs(delta[1])<=.040 and sign*dest[1]>.045 and sign*start[1]>.10,'not previously inspected')
            x,y,z=cloud(prev).reshape(-1,3).T
            route=(direction*y>.158)&(direction*y<abs(delta[1])+.21)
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
            yes((-.255 if farther else -.228)<p[0]<.017 and min(start[1],dest[1])-.025<p[1]<max(start[1],dest[1])+.025,'unstable base')
            if farther:yes(-.255<p[0]<-.18 and abs(p[1]-start[1])<.021,"standoff drift")
            elif name=='retreat':yes(abs(p[1])<.021,'retreat drift')
            else:yes(abs(p[0]-dest[0])<.021 and direction*(p[1]-start[1])>-.012,'side drift')
            if alternate and name=='center':yes(-.008<=p[1]*sign<.410,'actual alternate span')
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
    fragment_view,fragment_obs=v,d
    if k is None or abs(k['anchor'][1])>.47:
        if k is None:
            # A partial or missing handle permits inspection, never the arm.
            delta=.157
        else:
            delta=.210
        if 'face' in d and 'rejected' not in d:hint=d['face']+shift(v)[0]
        v,d=move('inspect',[0.,sign*delta])
        k=side(v,d,hint)
    yes(k is not None,'unresolved after inspection')
    yes(.446<k['anchor'][0]<.562 and .20<abs(k['anchor'][1])<.59,'new range')
    delta=sign*k['anchor'][1]-.263
    if .234<sign*k['anchor'][1]<.261 and sign*shift(v)[1]>.10:
        delta=-.040
    recovered=abs(delta)<.036 and v is not fragment_view
    if recovered:
        from .fragment import verify
        dx=verify(first,fragment_view,fragment_obs,v,d,k,sign,log.setdefault('recovered_fragment',{}))
        last,obs=move('standoff',[dx,0.])
        clear(last,obs)
        x,y,z=cloud(last).reshape(-1,3).T
        low=(x>-.24)&(x<.10)&(abs(y)<.145)&(z>.018)&(z<.673)
        obs['rear']=int(low.sum())
        yes(not low.any(),'post-move rear obstruction')
    else:
        if v is not fragment_view and (delta>.22 or sign*shift(v)[1]+delta>=.410):
            from .stance import decide
            delta=decide(first,fragment_view,fragment_obs,v,d,k,sign,log.setdefault('alternate',{}))
            alternate=True
        yes(.036<=abs(delta)<=.22,'no safe final viewpoint')
        last,obs=move('center',[0.,sign*delta])
    if alternate:
        clear(last,obs)
        yes(-.008<=sign*shift(last)[1]<.410,'final alternate span')
    verified=register(last,v,k,d,obs)
    if recovered:
        partial=register(last,fragment_view,fragment_obs['bars'][0],fragment_obs,{})
        yes(norm(verified['anchor']-partial['anchor'])<.002,'inconsistent final fragment')
    T=rotation(last['quat']).T@ref
    other=[a for a in obs['bars']if sign*(a['anchor']@T+shift(last))[1]>.040]
    yes(len(other)==1 and other[0] is verified,'ambiguous final side')
    return last,verified,obs
