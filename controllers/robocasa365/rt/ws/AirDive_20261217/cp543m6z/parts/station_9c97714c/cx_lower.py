"""Letting a held pan down into a basin. The hand cannot follow it to the floor: the forearm would touch the counter. It lets go above the floor,
with the handle over the basin too if there is a way, at the lowest height that leaves the arm clear."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
import k_plan as plan,k_see as see,k_vessel as vessel
def lower_in(st,c):
    def put(h_,P,L_,places,targets,note,work=9000):
        p,A=h_.pose();z0=h_.s['base'][2];load=vessel.level(L_,A);why={};T=cKDTree(st['basin_world']);turns=[0]+[s*k*.26 for k in range(1,13)for s in(1,-1)]
        for strict in(True,False):
            t=plan.WORK[0]
            for off in places:
                d=np.array([off[0],off[1],0.]);r=None
                for xy,z in targets:
                    e=xy-d[:2]
                    if not(.24<e[0]<.86 and np.hypot(*e)<.90):continue
                    r=r or plan.Router(P-d,z0,h_.q)
                    for dy in turns:
                        R1=Rot.from_rotvec([0,0,dy]).as_matrix()@A;under=-float((L_@R1.T)[:,2].min());hold=e-(R1@c)[:2]
                        if strict and T.query(see.tow(h_.s,np.r_[hold+d[:2],0.])[:2])[0]>.03:continue
                        for up in(.04,.08,.12,.16):
                            if plan.WORK[0]-t>work/2:break
                            p1=np.r_[hold,z+under+up];bad=r.end(h_.q,p1,R1,.03)
                            if bad:why[bad]=why.get(bad,0)+1;continue
                            way,w=r.go(h_.q,p,A,p1,R1,.03,load)
                            if way is None:k=str(w[-1][2])if w else'?';why[k]=why.get(k,0)+1;continue
                            note['let_down']=[round(float(up),2),round(float(dy),2),strict];return dict(way=way,p=p1,R=R1,off=np.array(off,float),xy=np.array(xy),turn=dy)
        note['no_put']=why;return None
    return put
