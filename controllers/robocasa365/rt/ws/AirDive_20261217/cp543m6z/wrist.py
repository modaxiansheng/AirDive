"""Read one already rendered 256px native wrist frame. No target labels."""
import numpy as np
def read(env,name='robot0_eye_in_hand'):
    assert name in ('robot0_agentview_right','robot0_eye_in_hand')
    k='video.'+name
    rgb=env.raw[k].copy()
    assert rgb.shape==(256,256,3) and rgb.dtype==np.uint8
    sim=env.native.sim
    cid=sim.model.camera_name2id(name)
    K=np.eye(3);K[0,0]=K[1,1]=128./np.tan(np.deg2rad(sim.model.cam_fovy[cid])/2)
    K[:2,2]=127.5
    T=np.eye(4)
    T[:3,3]=sim.data.cam_xpos[cid]
    T[:3,:3]=sim.data.cam_xmat[cid].reshape(3,3)@np.diag([1.,-1.,-1.])
    return dict(rgb=rgb,T=T,K=K)
def stamp(env,record):
    # Audit tool-frame convention only. Do not pass this to the controller.
    from scipy.spatial.transform import Rotation as R
    raw=env.raw
    b=R.from_quat(raw['state.base_rotation']).as_matrix()
    e=R.from_quat(raw['state.end_effector_rotation_relative']).as_matrix()
    ref=env.native.sim.data.site_xmat[env.site].reshape(3,3)
    err=np.rad2deg(R.from_matrix((b@e@R.from_euler('z',-np.pi/2).as_matrix()).T@ref).magnitude())
    record['grip_frame_deg']=float(err)
