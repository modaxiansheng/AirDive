"""Locate the high spout and a second, shorter lever in a cloud above the sink."""
import numpy as np
from depth import cloud
def columns(c,surface):
    x,y,z=c.reshape(-1,3).T
    area=(abs(y)<.51)&(x>.37)&(x<.90)&(z>surface+.027)&(z<surface+.35)
    if area.sum()<60:return []
    x,y,z=x[area],y[area],z[area]
    # Strip coherent vertical backsplash planes. Require transverse coverage
    # so a thin shaft cannot be identified as a wall.
    good=np.ones(x.shape,dtype=bool)
    for left in np.arange(.51,.91,.007):
        m=abs(x-left)<.005
        if m.sum()<175:continue
        span=len(np.unique(np.floor(y[m]/.045)))
        if span>=7:
            good&=abs(x-np.median(x[m]))>.004
    c=np.array([x,y,z]).T[good]
    up=c[(abs(c[:,1])<.30)&(c[:,0]>.5)&(c[:,0]<.84)&(c[:,2]>surface+.046)]
    if len(up)<30:return []
    # Find a thick vertical support for which there is a thinner,
    # approximately parallel line of points on its right.
    x,y,z=up.T
    out=[]
    for lateral in np.arange(-.24,.265,.012):
        possible=(abs(y-lateral)<.022)&(z<surface+.176)
        if possible.sum()<28:continue
        # If a gooseneck occludes the stem, its tip is a second vertical line.
        # Give both depth modes the same test and require a second lever.
        ranked=np.sort(x[possible])
        for pts in np.split(ranked,1+np.flatnonzero(np.diff(ranked)>.035)):
            if len(pts)<20:continue
            near=np.percentile(pts,19)
            base=(abs(x-near)<.018)&(abs(y-lateral)<.028)&(z<surface+.204)
            if base.sum()<40:continue
            mid=np.median(y[base])
            if abs(mid-lateral)>.015:continue
            a,b=np.percentile(up[base],[4,96],axis=0)
            layers=len(np.unique(np.floor((z[base]-surface)/.01)))
            if not (b[2]-a[2]>.054 and b[1]-a[1]>.014 and layers>=8):continue
            center_x=float(np.percentile(x[base],8)+.019)
            center_y=float((a[1]+b[1])*.5)
            direct=up[(y<center_y-.041)&(y>center_y-.103)&(abs(x-center_x)<.024)&(z<surface+.22)]
            if len(direct)<6:continue
            top=float(direct[:,2].max())
            if not surface+.104<top<surface+.215:continue
            lever=direct[direct[:,2]>top-.037]
            if len(lever)<4 or np.ptp(lever[:,2])<.018:continue
            if np.ptp(lever[:,0])>.018 or np.ptp(lever[:,1])>.032:continue
            lx,ly=np.median(lever[:,:2],axis=0)
            if not .047<center_y-ly<.100:continue
            if np.sum(lever[:,2]>top-.015)<2:continue
            high=up[(up[:,1]>center_y-.030)&(up[:,1]<center_y+.030)&(up[:,2]>top+.024)&(up[:,0]<center_x+.022)]
            if len(high)<6:continue
            score=int(min(14,layers)*7+min(len(high),45)+base.sum()+min(len(lever),36))
            out.append(dict(stem=[center_x,center_y],lever=[float(lx),float(ly),top],
                        high=len(high),shaft=int(base.sum()),n=len(lever),score=score))
    best=[]
    for q in sorted(out,key=lambda e:-e['score']):
        if not any(np.linalg.norm(np.subtract(p['lever'],q['lever']))<.032 for p in best):best.append(q)
    return best
def locate(f,r):
    pc=cloud(f)
    bank=columns(pc,r['surface']); r['pairs']=bank
    if len(bank)!=1:return None,'ambiguous lever'
    q=bank[0]
    sx,sy=q['stem']
    x,y,z=q['lever']
    # Low position and a finger-thick clearance for sideways travel.
    if x>.815:return None,'outside reach'
    entry=y+min(.032,(sy-y)*.405)
    if sy-entry<.032:return None,'slot too narrow'
    r['slot']=[x,entry,z]
    return np.array([x,entry,z]),'candidate'
if __name__=='__main__':
    import glob,json
    for filename in sorted(glob.glob('ad543doort1-panels/*.panel.npz')):
        f=dict(np.load(filename));r=json.load(open(filename.replace('-panels','-trace').replace('.panel.npz','.result.json')))['outcome']
        p,t=locate(f,r);print(filename,p,t,r['pairs'])
    import offline,policy
    for f in offline.samples():
        r={};assert policy.supported(f,r)
        p,t=locate(f,r);print(t,p,len(r['pairs']))
