"""A second view of a right-hand lever when the spout hides the shaft in left depth."""
import numpy as np
from scipy.spatial import cKDTree
from depth import cloud,rotation
def tower(frame,surface):
    q=cloud(frame).reshape(-1,3);x,y,z=q.T;h=z-surface
    m=(x>.51)&(x<.84)&(abs(y)<.25)&(h>.082)&(h<.205)
    for a in np.arange(.51,.91,.007):
        wall=m&(abs(x-a)<.005)
        if wall.sum()>90 and np.ptp(y[wall])>.31:m &= abs(x-np.median(x[wall]))>.004
    p=q[m]
    if not 40<=len(p)<=900:return []
    idx=cKDTree(p[:,:2]);slots=[]
    for x,y,z in p:
        a=p[idx.query_ball_point([x,y],.022)]
        levels=len(np.unique(np.floor(a[:,2]/.009)))
        if levels<10:continue
        (x0,y0,z0),(x1,y1,z1)=np.quantile(a,[.07,.95],axis=0)
        if not (.014<y1-y0<.046 and z1-z0>.072):continue
        sx=float(x0+.018);sy=float((y0+y1)*.5)
        top=(abs(q[:,0]-sx)<.037)&(abs(q[:,1]-sy)<.038)&(h>.186)&(h<.40)
        base=(abs(q[:,0]-sx)<.033)&(q[:,1]<sy-.032)&(q[:,1]>sy-.106)&(h>.028)&(h<.086)
        if top.sum()<8 or base.sum()<8:continue
        slots.append((levels,len(a),sx,sy,int(top.sum()),int(base.sum())))
    picked=[]
    for row in sorted(slots,reverse=True):
        if all(np.linalg.norm(np.subtract(row[2:4],a[2:4]))>.046 for a in picked):picked.append(row)
    return picked
def matching(first,right,post,surface,r):
    if np.linalg.norm(first['base'][:2]-post['base'][:2])>.003 or np.linalg.norm(first['quat']-post['quat'])>.004:return []
    towers=tower(post,surface);r['towers']=towers
    if len(towers)!=1:return []
    _,_,x,y,high,foot=towers[0];T=right['T'];k=right['K'];M=rotation(post['quat'])
    pos=np.r_[post['base'][:2],0.]
    def pixel(p):
        u=(np.asarray(p)@M.T+pos-T[:3,3])@T[:3,:3]@k.T
        return u[:2]/u[2]
    def atX(u,v):
        ray=(T[:3,:3]@np.linalg.solve(k,np.r_[u,v,1.]))@M
        o=(T[:3,3]-pos)@M
        return o+(x-o[0])*ray/ray[0]
    a,b=pixel([x,y-.04,surface+.208]);c,d=pixel([x,y-.109,surface+.047])
    v0=int(np.floor(min(b,d)));v1=int(np.ceil(max(b,d)))
    u0=int(np.floor(min(a,c)));u1=int(np.ceil(max(a,c)))
    r['window']=[u0,v0,u1,v1]
    if not(4<=u0<u1<=251 and 0<=v0<v1<=254):return []
    grey=right['rgb'].astype(float).mean(-1)
    bank=[]
    for u in range(u0,u1+1):
        for w in (1,2,3):
            s=grey[v0:v1+1]
            l=s[:,u-2];mid=s[:,u:u+w].mean(1);rr=s[:,u+w+1]
            delta=np.minimum(l,rr)-mid
            idx=np.where((delta>25)&(mid<139))[0]+v0
            if len(idx)<5:continue
            for seq in np.split(idx,1+np.flatnonzero(np.diff(idx)>1)):
                if not 5<=len(seq)<=16:continue
                xmid=u+(w-1.)*.5
                tip=atX(xmid,seq[0]-.25)
                bottom=atX(xmid,seq[-1]+.25)
                ly=float((tip[1]+bottom[1])*.5);lz=float(tip[2])
                if not .047<y-ly<.101 or not surface+.100<lz<surface+.20 or not .029<lz-bottom[2]<.129:continue
                if bottom[2]>surface+.104:continue
                # Require a lower section at the observed support and reject
                # isolated wall or cabinet features in the right image.
                q=cloud(post).reshape(-1,3)
                foot=q[(abs(q[:,0]-x)<.038)&(abs(q[:,1]-ly)<.024)&(q[:,2]>surface+.032)&(q[:,2]<surface+.102)]
                if len(foot)<5:continue
                rdelta=float(delta[seq-v0].mean())
                bank.append(dict(stem=[x,y],lever=[x,ly,lz],foot=int(len(foot)),width=w,n=len(seq),u=xmid,v=[int(seq[0]),int(seq[-1])],contrast=rdelta,score=len(seq)+.017*rdelta,high=high))
    distinct=[]
    for p in sorted(bank,key=lambda b:-b['score']):
        if all(np.linalg.norm(np.subtract(p['lever'],q['lever']))>.021 for q in distinct):distinct.append(p)
    return distinct
def rescue(first,right,post,report):
    old=report['pairs']
    bank=matching(first,right,post,report['surface'],report)
    report['stereo_candidates']=bank
    if len(bank)!=1 or len(old)>1:return None,'missing independent lever'
    b=bank[0]
    if old and np.linalg.norm(np.subtract(old[0]['lever'],b['lever']))>.012:return None,'lever disagreement'
    if not old:report['pairs']=[b]
    sx,sy=report['pairs'][0]['stem']
    x,y,z=report['pairs'][0]['lever']
    # Keep both existing shaft clearances. For a narrow slot, a smaller
    # shift is allowed only if both observations agree on the target.
    entry=min(y+min(.032,(sy-y)*.405),sy-.033,b['stem'][1]-.033)
    report.update(slot=[x,entry,z],slot_bounds=[sy-entry,entry-y,b['stem'][1]-entry,entry-b['lever'][1]])
    if min(sy-entry,b['stem'][1]-entry)<.032 or min(entry-y,entry-b['lever'][1])<.016:return None,'unconfirmed finger slot'
    if not .60<x<.805 or z-report['surface']<.108:return None,'unconfirmed reach'
    return np.array(report['slot']),'recovered lever'
