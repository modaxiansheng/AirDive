"""RGB-D geometry only. No simulator access in the preview or gate."""
import hashlib
import numpy as np
from scipy.ndimage import distance_transform_edt
from airdive.api import Camera,Observation
from airdive.planner import PlanningError
from airdive_v3 import bowls
import shallow,nest

def image(o):
    c=o.camera
    return hashlib.sha256(b''.join(x.tobytes() for x in (c.rgb,c.depth,c.K,c.T))).hexdigest()

def project(o,radius=2.):
    # Calibrated raster from pixels in the initial agentview only.
    c=o.camera
    y,x=np.nonzero(np.isfinite(c.depth)&(c.depth>0))
    p=((np.c_[x,y,np.ones_like(x)]@np.linalg.inv(c.K).T)*c.depth[y,x,None])@c.T[:3,:3].T+c.T[:3,3]
    f=256/np.tan(np.pi/8)
    K=np.array([[f,0,383.5],[0,f,255.5],[0,0,1.]])
    T=np.array([[0.,1,0,0],[1,0,0,0],[0,0,-1,1.08+o.table_z],[0,0,0,1]])
    d=T[2,3]-p[:,2]
    uv=p[:,1::-1]*f/np.maximum(d[:,None],1e-5)+K[:2,2]
    u,v=np.rint(uv).astype(np.int64).T
    ix=np.flatnonzero((u>=0)&(u<768)&(v>=0)&(v<512)&(d>0))
    front=ix[np.argsort(d[ix],kind='stable')]
    chosen=front[np.unique(768*v[front]+u[front],return_index=True)[1]]
    depth=np.full((512,768),np.nan);rgb=np.zeros((512,768,3),dtype=np.uint8)
    row,col=v[chosen],u[chosen]
    depth[row,col]=d[chosen];rgb[row,col]=c.rgb[y[chosen],x[chosen]]
    dist,adj=distance_transform_edt(~np.isfinite(depth),return_indices=True)
    hole=(dist>0)&(dist<=radius)
    ref=tuple(adj[:,hole])
    depth[hole]=depth[ref];rgb[hole]=rgb[ref]
    return Observation(o.instruction,Camera(rgb,depth,K,T),o.arms,o.table_z)

def preview(o):
    text=' '.join(o.instruction.strip(' .').lower().split())
    top=project(o)
    tray=shallow.locate(top)
    goal=shallow.source(text)
    why=[]
    if tray is None:why.append('no_unique_empty_tray')
    item={'raster_hash':image(top),'tray':tray,'uncertain':why}
    if goal is not None and not goal[1]:
        found=shallow.package(top,goal[0])
        if not found:why.append('no_named_package')
        else:
            item['package']=found[0]
            if tray is not None and np.all(abs(found[0]['xy']-tray['xy'])<=tray['size']/2+.01):
                why.append('overlap')
    else:
        pts=sorted(bowls.locate(top)['bowl'],key=lambda p:p[1])
        item['rims']=pts
        if len(pts)!=2:why.append('no_pair')
        elif pts[1][1]-pts[0][1]<(.10 if goal else .13):why.append('not_separated')
        if not goal and tray is not None and nest.arrange(top,nest.parse(text)) is None:
            why.append('unresolved_nesting')
    return top,item

class Sensor:
    def __init__(self,arm,render):
        self.arm=arm;self.render=render;self.log=[];self.frames=[]
    def __call__(self,env,obs,*args,**kw):
        rec={'step':env.steps,'view':False}
        self.log.append(rec)
        if len(self.log)==1 and self.arm!='D':
            raster,rec['preview']=preview(obs)
            if self.arm=='N' or not rec['preview']['uncertain']:
                rec['source']='first_only'
                return raster
        elif len(self.log)>1 and self.arm=='N':
            rec['source']='stop_changed'
            raise PlanningError('changed relation requires a fresh observation')
        rec['source']='direct' if self.arm=='D' else ('uncertain' if len(self.log)==1 else 'changed')
        frame=self.render(env,obs,*args,**kw)
        rec.update(view=True,image=image(frame))
        self.frames.append(frame)
        return frame
