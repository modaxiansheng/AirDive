"""Extra transport-only RGB-D hypothesis for a previously confirmed held bowl."""
import numpy as np
from contextvars import ContextVar
from contextlib import contextmanager
from unittest.mock import patch
import guard527 as g

_prediction = ContextVar("active_transport",default=None)


def recover(obs, expected, confirmed, scene, log):
    """Only during high transport after a positive lift check. Never a placement check."""
    prior=confirmed.get("lift")
    if prior is None or len(scene["plate"])!=1:
        return
    if expected[2]-obs.table_z < .120 or any(g.norm(x-expected)<=.070 for x in scene["bowl"]):
        return
    rec=dict(accepted=False,reason='insufficient support')
    log.append(rec)
    c=obs.camera
    y,x=np.indices(c.depth.shape)
    rays=np.stack((x,y,np.ones_like(x)),axis=-1)
    cloud=rays @ (c.T[:3,:3] @ np.linalg.inv(c.K)).T * c.depth[...,None] + c.T[:3,3]
    h=cloud[...,2]-obs.table_z
    red,green,blue=np.moveaxis(c.rgb.astype(np.int16),-1,0)
    brass=(c.depth>0)&(h>.032)&(h<.34)&np.isfinite(h)&(red-blue>23)&(green-blue>20)&(abs(red-green)<5)
    mask=brass&(np.linalg.norm(cloud[...,:2]-expected[:2],axis=-1)<=.070)&(np.abs(cloud[...,2]-expected[2])<=.030)
    pts=cloud[mask]
    rec['n']=len(pts)
    if len(pts)<13:
        return
    rims=g.bowls._rims(mask,cloud)
    rec.update(reason='ambiguous or missing rim',rim_count=len(rims))
    if len(rims)!=1:
        return
    # Demand agreement across the whole supported arc. Retain the full scene candidates.
    center,r=g.bowls._circle(pts[:,:2])
    residual=float(np.median(np.abs(np.linalg.norm(pts[:,:2]-center,axis=1)-r)))
    candidate=rims[0]
    angles=np.sort(np.arctan2(pts[:,1]-center[1],pts[:,0]-center[0]))
    coverage=2*np.pi-float(np.max(np.diff(np.r_[angles,angles[0]+2*np.pi])))
    delta=candidate-expected
    rec.update(reason='incoherent geometry',center=candidate.tolist(),radius=float(r),median_m=residual,
               coverage_rad=coverage,gap_m=float(g.norm(delta)),drift_m=float(g.norm(delta-prior)))
    if (not .043<r<.070 or not residual<=.0025 or not coverage>=np.pi/2
            or not g.norm(candidate-np.r_[center,np.median(pts[:,2])])<=.005
            or not g.norm(delta)<=.030 or not g.norm(delta-prior)<=.030):
        return
    scene['bowl'].append(candidate)
    rec.update(accepted=True,reason='local transport candidate')


@contextmanager
def installed(log):
    detect=g.detect
    confirmed={}
    def merged(obs):
        scene=detect(obs)
        info=_prediction.get()
        if info is not None:
            phase,expected=info
            if phase=='lift':
                close=[x-expected for x in scene['bowl'] if g.norm(x-expected)<=.030]
                confirmed.clear()
                if len(close)==1:
                    confirmed[phase]=close[0]
            if phase=='transport':
                recover(obs,expected,confirmed,scene,log)
        return scene
    with patch.object(g,'execute',execute),patch.object(g,'detect',merged):
        yield

def execute(servo, p, audit):
    """Consume once. Stop on uncertain feedback; never relaunch Q4 after a command."""
    audit["feedback"] = []
    offset = p.source - p.commands[1][1]
    for arm, xyz, opening, yaw, phase, kwargs in p.commands:
        env = servo.env
        if servo.done:
            return
        before = env.steps
        g.require(before < env.max_steps, "budget exhausted")
        servo.move(arm, xyz, opening, yaw, phase, **kwargs)
        g.require(before < env.steps <= env.max_steps, "step accounting")
        if servo.done:
            audit["terminal_phase"] = phase
            return
        state = env.proprio()[arm]
        err = float(g.norm(state.xyz - xyz))
        audit["feedback"].append(dict(phase=phase, error=err, width=float(state.opening)))
        g.require(err <= (.010 if phase in ("lower", "place", "grasp") else .018),
                phase + " residual")
        g.require(0 <= state.opening <= 1, "invalid gripper")
        if phase in ("approach", "lower", "release"):
            g.require(state.opening >= .60, phase + " opening")
        if phase in ("lift", "clear", "transport", "place"):
            g.require(.025 < state.opening < .85, phase + " grip")
            token = _prediction.set((phase,state.xyz+offset))
            try:
                now = g.detect(env.observe())
            finally:
                _prediction.reset(token)
            expected = state.xyz + offset
            matches = [v for v in now["bowl"] if g.norm(v - expected) <= .030]
            g.require(len(matches) == 1, phase + " bowl follow")
            g.require(len(now["plate"]) == 1 and g.norm(now["plate"][0] - p.plate) < .025,
                    phase + " plate changed or occluded")

