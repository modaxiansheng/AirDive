"""Keep geometry; order the transports to prevent a released block from intercepting a future descent."""
import itertools
from time import perf_counter
import numpy as np

BASE=(0,2,1)
PERMS=list(itertools.permutations(BASE))
def schedule(parts,goals,detail):
    if detail['at_step']!=0:return BASE
    t=perf_counter()
    pos=np.array([p.xy for p in parts],float)
    sides=np.array([max(p.size) for p in parts],float)
    G=np.array(goals,float)
    if pos.shape!=(3,2) or G.shape!=(3,2) or sides.shape!=(3,) or not all(np.isfinite(a).all() for a in (G,pos,sides)) or min(sides)<=0:
        raise ValueError('invalid row input')
    # Once i is released the open fingers picking j must clear it.
    # 89 mm finger sweep + 5 mm release + 4 mm approach + half diagonal.
    gap=np.linalg.norm(G[:,None,:]-pos[None,:,:],axis=2)-.098-sides[:,None]/np.sqrt(2.)
    def edges(p):return [(p[0],p[1]),(p[0],p[2]),(p[1],p[2])]
    def margin(p):return min(float(gap[i,j])for i,j in edges(p))
    safe=[p for p in PERMS if margin(p)>0]
    # Preserve baseline whenever already clear, or no fully clear order exists.
    # Prefer keeping the centre slot last, then maximum worst clearance.
    p=BASE if BASE in safe or not safe else max(safe,key=lambda a:(a[2]==1,margin(a)))
    detail['execution_order']=list(p)
    detail['sweep533']=dict(changed=p!=BASE,feasible=len(safe),baseline=margin(BASE),chosen=margin(p),gap=gap.tolist(),ms=(perf_counter()-t)*1e3)
    return p
