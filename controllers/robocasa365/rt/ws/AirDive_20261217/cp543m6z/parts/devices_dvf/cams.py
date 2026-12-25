"""Host side: the three standard robot cameras as calibrated RGB-D, plus proprioception. For any host that owns an adapter env.
grab=cams.grabber(env[, proprio][, keep]); grab(name, camera='left'|'right'|'wrist'). Rendering does not advance the simulation."""
import numpy as np
CAMS=dict(left='robot0_agentview_left',right='robot0_agentview_right',wrist='robot0_eye_in_hand')
def state(env):
    d=env.raw;p=env.proprio()['right'];a=lambda k:np.asarray(d[k]).copy()
    return dict(hand=p.xyz.copy(),opening=p.opening,base=a('state.base_position'),quat=a('state.base_rotation'),arm=a('state.end_effector_position_relative'),rot=a('state.end_effector_rotation_relative'))
def read(env,camera,size=256):
    c=CAMS[camera];sim=env.native.sim;sim._render_context_offscreen.gl_ctx.make_current()
    q,t=sim.data.qpos.copy(),sim.data.time
    rgb,z=sim.render(width=size,height=size,camera_name=c,depth=True);rgb=np.ascontiguousarray(rgb[::-1]);z=np.asarray(z[::-1],float).reshape(size,size)
    assert np.array_equal(q,sim.data.qpos)and t==sim.data.time
    m=sim.model;near=m.vis.map.znear*m.stat.extent;far=m.vis.map.zfar*m.stat.extent;depth=near/(1.-z*(1.-near/far));depth[(z<0)|(z>=1)]=np.nan
    i=m.camera_name2id(c);f=size/2./np.tan(np.deg2rad(m.cam_fovy[i])/2);K=np.array([[f,0,size/2.-.5],[0,f,size/2.-.5],[0,0,1.]]);T=np.eye(4)
    T[:3,3]=sim.data.cam_xpos[i];T[:3,:3]=sim.data.cam_xmat[i].reshape(3,3)@np.diag([1.,-1.,-1.])
    return dict(rgb=rgb,depth=depth,K=K,T=T)
def grabber(env,proprio=None,keep=None,limit=60):
    """keep(name,camera,frame) may store the frame. An unknown camera raises instead of returning another view."""
    used=[]
    def grab(name,camera='left'):
        if camera not in CAMS:raise ValueError('no such camera '+repr(camera))
        assert name.isidentifier() and name not in used and len(used)<limit
        v=dict(read(env,camera),**(proprio()if proprio else state(env)));used.append(name)
        if keep:keep(name,camera,v)
        return v
    return grab
