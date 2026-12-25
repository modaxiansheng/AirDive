"""Only the robot's own three cameras may draw a picture. Installed right after the reset, for every part, at the one place where MuJoCo draws.
Each drawn scene is compared with the present pose and the opening angle that the three mounted cameras had at the reset. A free camera, another named camera or
a moved robot camera raises before anything is drawn."""
import numpy as np
NAMES=('robot0_agentview_left','robot0_agentview_right','robot0_eye_in_hand')
class VirtualCamera(RuntimeError):pass
def install(env,record):
    import mujoco
    sim=env.native.sim;m=sim.model._model;live=sim.data._data;native=mujoco.mjr_render;log=record['eyes']=dict(drawn=0,refused=[])
    base={}
    for n in NAMES:
        i=int(sim.model.camera_name2id(n));q=np.array(m.cam_quat[i],float);R=np.zeros(9);mujoco.mju_quat2Mat(R,q)
        if int(m.cam_mode[i])!=int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED):raise RuntimeError('camera is not mounted: '+n)
        base[n]=(int(m.cam_bodyid[i]),np.array(m.cam_pos[i],float),R.reshape(3,3),float(np.tan(np.deg2rad(float(m.cam_fovy[i]))/2)))
    def which(scn):
        a,b=scn.camera[0],scn.camera[1];pos=(np.array(a.pos,float)+np.array(b.pos,float))/2;f,u=np.array(a.forward,float),np.array(a.up,float);t=(float(a.frustum_top)-float(a.frustum_bottom))/2/float(a.frustum_near)
        for n,(body,p,R,tan)in base.items():
            B=np.array(live.xmat[body],float).reshape(3,3);x=np.array(live.xpos[body],float)+B@p;C=B@R
            if np.abs(pos-x).max()<1e-3 and np.abs(f+C[:,2]).max()<1e-3 and np.abs(u-C[:,1]).max()<1e-3 and abs(t-tan)<1e-3*max(1.,tan):return n
        return None
    def draw(viewport,scn,con):
        n=which(scn)
        if n is None:
            a=scn.camera[0];log['refused'].append([int(env.steps),np.round(np.array(a.pos,float),3).tolist(),np.round(np.array(a.forward,float),3).tolist()])
            raise VirtualCamera('only the three robot cameras may be used')
        log['drawn']+=1;return native(viewport,scn,con)
    mujoco.mjr_render=draw
    try:
        from mujoco import _render
        _render.mjr_render=draw                    # mujoco.Renderer calls it here
    except ImportError:pass
    return which
