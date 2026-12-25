from .pull import *
def verify(first,v,d,last,obs,k,sign,log):
    yes(len(d.get('bars',()))==len(obs['bars'])==1,'not a unique fragment pair')
    before=d['bars'][0]
    yes(not before['full'] and k['full']and obs['bars'][0]is k,'no upgrade')
    yes(.446<k['anchor'][0]<.470 and .250<abs(k['anchor'][1])<.298,'non-transferable distance')
    T=rotation(first['quat'])
    def side(c,q):return sign*(q['anchor']@rotation(c['quat']).T@T+(c['base']-first['base'])@T)[1]
    yes(side(v,before)>.040 and side(last,k)>.040,'different side')
    named=register(last,v,before,d,{})
    yes(norm(k['anchor']-named['anchor'])<.002,'different candidate')
    clear(last,log)
    x,y,z=cloud(last).reshape(-1,3).T
    low=(x>-.24)&(x<.10)&(abs(y)<.145)&(z>.018)&(z<.673)
    seen=(x>-.20)&(x<=.02)&(abs(y)<.17)&(z>1.112)&(z<1.195)
    log.update(rear=int(low.sum()),seen=int(seen.sum()))
    yes(log['seen']>0 and log.get('rear_clearance',0)>.030 and not low.any(),'insufficient rear evidence')
    optical=dict(face=obs['face'])
    sweep(last,k,optical)
    log['min_gap']=float(np.min(optical['clearance_mm']))
    yes(optical['extension']['eligible'],'unverified withdrawal corridor')
    shift=(last['base']-first['base'])@T
    dx=max(-.046,-.250-shift[0],k['anchor'][0]-.504)
    yes(-.046<=dx<=-.036 and -.210<=shift[0]<-.180,'invalid secondary distance')
    log['increment']=float(dx)
    return dx
