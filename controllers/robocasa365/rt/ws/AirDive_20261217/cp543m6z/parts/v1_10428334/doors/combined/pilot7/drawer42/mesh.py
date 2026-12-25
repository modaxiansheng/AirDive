"""Read only the public visual arm tool files; never the environment's scene."""
import numpy as np, hashlib
from pathlib import Path
def stl(root):
    mesh=root/'meshes/panda_gripper'
    expected=['fdeb1a924b8d0f1f997f47d6d8af102c7290a1d5144145efdc39501dc13f0fa1','e49613148a74f1ba9b5793813078e5becf15833e0296073dc1c523508be35ae4']
    out=[]
    for key,h in zip(['hand','finger'],expected):
        src=(mesh/(key+'_vis.stl')).read_bytes()
        assert hashlib.sha256(src).hexdigest()==h
        dt=np.dtype([('n','<3f'),('p','<f',(3,3)),('tag','<u2')])
        faces=np.frombuffer(src,offset=84,dtype=dt)['p'].astype('f8')
        assert len(faces)==int.from_bytes(src[80:84],'little')
        out.append(np.stack([-faces[:,:,1],faces[:,:,0],faces[:,:,2]-(.097 if key=='hand'else .0446)],axis=-1))
    return out
if __name__=='__main__':
 import os
 for f in stl(Path(os.environ['ROBOSUITE_ASSETS'])/'grippers'):
    q=np.unique(f.reshape(-1,3),axis=0);print(f.shape,len(q),np.round(q.min(0),4),np.round(q.max(0),4))
def flange():
    import os
    from scipy.spatial.transform import Rotation
    if 'CASA540_PROJECT' in os.environ:
        root=Path(os.environ['CASA540_PROJECT']).parent/'rc365_20261216/src/robosuite/robosuite/models/assets/robots/panda'
    else:root=Path(os.environ['ROBOSUITE_ASSETS'])/'robots/panda'
    fixed=Path(__file__).with_name('arm_meshes.txt').read_text()
    points=[]
    for i in range(8):
        tag=f'obj_meshes/link7_vis/link7_vis_{i}.obj'
        raw=(root/tag).read_bytes()
        assert hashlib.sha256(raw).hexdigest()+'  '+tag in fixed
        points.extend([list(map(float,l.split()[1:]))for l in raw.splitlines()if l.startswith(b'v ')])
    A=Rotation.from_quat([0.,0.,-.383,.924])*Rotation.from_euler('z',-np.pi/2)
    return (np.array(points)-[0.,0.,.1065+.097])@A.as_matrix()
