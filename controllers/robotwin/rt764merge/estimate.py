"""Evaluate relative geometry of the two distal tools. Angles are not state labels."""
from itertools import product
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
import numpy as np
import arm

def tool(model,angle):
    k=model.k
    mask=k.indices==7
    pts=k.centres[mask]-np.array([arm.PAD,0.,0.])
    return [(pts@Rotation.from_euler('ZY',[angle+d,np.pi/2]).as_matrix().T,k.radii[mask])for d in (0.,np.pi)]

def envelope(models,yaw,start,end,*,synchronized=False):
    """Exact minimum separation along two straight vertical-tool tip paths.
    Nominal synchronized or independent progress on the same phase.
    """
    pair=[tool(models[a],yaw[j])for j,a in enumerate(('left','right'))]
    d=end-start
    values=[]
    for (p,s),(q,t) in product(*pair):
        offsets=(p+start[0])[:,None,:]-(q+start[1])[None,:,:]
        def segment(o,vec):
            frac=np.clip(-(o@vec)/max(1e-16,float(vec@vec)),0.,1.)
            return np.linalg.norm(o+frac[:,:,None]*vec,axis=2)
        if synchronized:g=segment(offsets,d[0]-d[1])
        else:
            ds=np.array([d[0],-d[1]]).T
            # Minimum on the four line boundaries and projected interior, if full rank.
            g=np.minimum.reduce([segment(offsets,d[0]),segment(offsets-d[1],d[0]),
                                 segment(offsets,-d[1]),segment(offsets+d[0],-d[1])])
            if np.linalg.matrix_rank(ds)==2:
                f=-offsets@np.linalg.pinv(ds).T
                valid=((f>=0.)&(f<=1.)).all(axis=2)
                g[valid]=np.minimum(g[valid],np.linalg.norm((offsets+f@ds.T)[valid],axis=1))
        values.append(float((g-(s[:,None]+t[None,:])).min()))
    return values
