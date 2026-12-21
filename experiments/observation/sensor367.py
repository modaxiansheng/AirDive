"""Input construction only. The controller never receives group, condition or goal metadata."""
from dataclasses import replace
import numpy as np
from airdive_v3.fixtures import _scene
def pair(obs,condition,mask_type):
    assert condition in ('natural','full','local')
    if condition=='natural':return obs,obs,0
    xyz,_=_scene(obs)
    x,y,z=np.moveaxis(xyz,2,0)
    if mask_type=='natural':
        m=np.isfinite(z)&(x>-.045)&(x<.240)&(y>-.200)&(y<-.020)&(z>.145)&(z<.235)
    else:
        assert mask_type=='support'
        m=np.isfinite(z)&(z>.040)&(z<.104)
    depth=obs.camera.depth.copy()
    depth[m]=0
    missing=replace(obs,camera=replace(obs.camera,depth=depth))
    return missing,obs if condition=='full' else missing,int(m.sum())
