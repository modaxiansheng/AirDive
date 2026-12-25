"""Necessary reach conditions from the public ALOHA AgileX URDF. Not a collision or IK test."""
from pathlib import Path
from dataclasses import dataclass
import hashlib,math,xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import yaml
ARMS=('left','right')
PAD=.08457+(.056+.071)/2
URDF='097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a'
CONFIG='a4f043d2d4b44cca5ec47fb498a3194da3f87ff9530dcbfdcee1539a44423d57'
def check(value,reason='unexpected robot configuration'):
    if not value:raise ValueError(reason)
def load_bytes(path,digest):
    raw=path.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==digest,'robot signature')
    return raw

def chain(directory,prefix):
    cfg=yaml.safe_load(load_bytes(directory/'config.yml',CONFIG))
    xml=ET.fromstring(load_bytes(directory/cfg['urdf_path'],URDF))
    check(cfg['dual_arm'] and cfg['gripper_bias']==.12 and cfg['robot_pose']==[[0,-.65,0,.707,0,0,.707]])
    check(np.allclose(np.asarray(cfg['global_trans_matrix'])@cfg['delta_matrix'],np.diag([1,-1,-1])))
    pose=cfg['robot_pose'][0]
    joints=[(np.asarray(pose[:3]),Rotation.from_quat(np.roll(pose[3:],-1)).as_matrix(),None)]
    parent='footprint'
    for name in [prefix+'_base_joint']+[prefix+'_joint'+str(i)for i in range(1,7)]:
        t=xml.find(f"joint[@name='{name}']")
        check(t.find('parent').get('link')==parent)
        parent=t.find('child').get('link')
        org=t.find('origin')
        xyz=np.fromstring(org.get('xyz'),sep=' ')
        mat=Rotation.from_euler('xyz',np.fromstring(org.get('rpy'),sep=' ')).as_matrix()
        axis=np.fromstring(t.find('axis').get('xyz'),sep=' ')if t.get('type')!='fixed'else None
        joints.append((xyz,mat,axis))
    return joints

def fk(chain,q):
    q=np.asarray(q,float)
    check(q.shape[-1]==6)
    p=np.zeros(q.shape[:-1]+(3,))
    R=np.broadcast_to(np.eye(3),p.shape+(3,))
    path=[]
    for i,(xyz,mat,axis)in enumerate(chain):
        p=p+R@xyz
        R=R@mat
        if axis is not None:
            V=Rotation.from_rotvec((q[...,i-2,None]*axis).reshape(-1,3)).as_matrix()
            R=R@V.reshape(R.shape)
        path.append((p,R))
    return p+R[...,0]*PAD,R[...,0],path

@dataclass(frozen=True)
class Arm:
    centre:np.ndarray
    reach:float
    horizontal:float
    tip:float
    home:np.ndarray
    def slack(self,tcp,axis=np.array([0.,0.,-1.])):
        tcp=np.asarray(tcp,float);axis=np.asarray(axis,float)
        if not np.isfinite(tcp).all()or not np.isfinite(axis).all():raise ValueError('invalid point')
        if not np.allclose(np.linalg.norm(axis,axis=-1),1.,atol=1e-7,rtol=0):raise ValueError('invalid axis')
        wrist=tcp-axis*self.tip-self.centre
        general=self.reach-np.linalg.norm(wrist,axis=-1)
        vertical=self.horizontal-np.linalg.norm(wrist[...,:2],axis=-1)
        straight=np.linalg.norm(axis[...,:2],axis=-1)<1e-10
        return np.where(straight,np.minimum(vertical,general),general)

def parameters(seq):
    xyz={i-1:t[0] for i,t in enumerate(seq[1:],1)}
    mat={i-1:t[1] for i,t in enumerate(seq[1:],1)}
    check(np.array_equal([x[2]for x in seq[2:]],np.eye(3)[[2,1,1,1,2,0]]))
    check(all(np.allclose(mat[i],np.eye(3))for i in (1,2,4)))
    check(np.allclose(mat[6][:,0],[1.,0.,0.]) and np.allclose(mat[5][:,2],[0.,0.,1.]))
    check(abs(xyz[5][2]+xyz[6][2])<1.e-12 and xyz[6][1]==0.)
    zero,axis,path=fk(seq,np.zeros(6))
    # R1 preserves world Z, R2 preserves local Y, R3/R4 only rotate about Y.
    check(np.allclose(path[2][1][:,2],[0.,0.,1.]))
    centre=path[2][0]+[0,0,xyz[2][2]]
    # Subtract the tip offset and J6 X offset along the tool axis. The
    # opposed J5/J6 Z offsets cancel under any J5 angle.
    base=np.linalg.norm(xyz[2][:2])+np.linalg.norm(xyz[3])+np.linalg.norm(xyz[4])
    # Upright tool X lies in the J4 XY plane. J4 Y has vertical component
    # bounded by eps, so J4 X must have horizontal norm at most eps.
    eps=float(np.linalg.norm(mat[3][[0,2],1]))
    return Arm(centre,base+np.linalg.norm(xyz[5][:2]),base+abs(xyz[5][1])+abs(xyz[5][0])*eps,PAD+xyz[6][0],zero)

def load(directory):
    return {k:parameters(chain(Path(directory),p))for k,p in zip(ARMS,['fl','fr'])}
