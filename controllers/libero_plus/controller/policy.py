"""Independent simulation-only preview with the original low-level guard. No ID inputs."""
from unittest.mock import patch
from contextlib import contextmanager
from types import SimpleNamespace
import time,numpy as np
import strategy,guard527 as g,local_rim
from relations import review

class Capture(Exception):
    pass
class Preview:
    def __init__(self,env):
        self.done=False;self.log=[]
        self.env=SimpleNamespace(steps=0,max_steps=env.max_steps,variant='plus',_wrapped_images=True,observe=env.observe)
    def move(self,arm,xyz,opening,yaw,phase,**kw):
        g.require(arm=='right' and opening==1 and phase=='approach','unsupported preview')
        raise Capture(np.asarray(xyz))

def build(obs,decision,remaining):
    g.require(decision.get('decision')=='proposal' and len(decision['plates'])==1 and len(decision['options'])==1,'no unique candidate')
    src,dst,way=decision['source'],decision['plates'][0],decision['preview']
    state=obs.arms['right'];arm=state.xyz
    g.require(np.isfinite(arm).all() and obs.table_z+.105<=arm[2]<obs.table_z+.75,'initial state')
    g.require(remaining>=160 and .11<g.norm(src[:2]-dst[:2])<.76,'travel or budget')
    p=g.Plan(src,dst,[])
    yaw=way['yaw'];delta=way['lower'][:2]-src[:2]
    side=np.sign(delta@np.array([-np.sin(yaw),np.cos(yaw)]))
    g.require(abs(side)==1,'invalid side')
    g.bowls.transfer(p,src,dst,side=side,yaw=yaw)
    g.require(all(np.allclose(m[1],way[m[4]],atol=1e-9,rtol=0)for m in p.commands[:2]),'preview changed')
    prev=arm
    for _,xyz,opening,angle,phase,kw in p.commands:
        g.require(np.isfinite([*xyz,opening,angle]).all()and g.norm(prev-xyz)<=.95 and g.norm(xyz[:2])<=.56 and
                  .006<xyz[2]-obs.table_z<.48,'workspace')
        prev=xyz
    scene=g.detect(obs)
    g.require(all(g.norm(v-dst)<.025 for v in scene['plate']),'plate conflict')
    finger=src[:2]+delta*(.086/.046)
    objects=scene['ramekin']+scene['bowl']
    g.require(all(g.norm(v[:2]-finger)>.065 for v in objects if g.norm(v-src)>.020),'finger clearance')
    g.require(all(g.norm(v[:2]-dst[:2])>.105 for v in objects),'occupied destination')
    g.clear(obs,arm,p.commands[0][1])
    return p

@contextmanager
def active(audit,frames):
    original=strategy.dispatch
    def policy(obs,servo,route,events,pots=None):
        env=servo.env
        g.require(not route and not servo.log and not servo.done and not env.steps and env.variant=='plus' and env._wrapped_images,'initial guard')
        g.require(g.execute is local_rim.execute,'feedback missing')
        before=time.perf_counter()
        prior=None
        try:answer=original(obs,Preview(env),route,events,pots)
        except Capture as exc:prior=exc.args[0]
        else:g.require(answer==(None,'no applicable skill'),'unexpected source plan')
        g.require(env.steps==0 and not servo.log,'preview not pure')
        audit['original_approach']=prior
        a=review(obs.instruction,obs.camera,obs.arms['right'].xyz,prior)
        audit['decision']=a;audit['planning_ms']=1000*(time.perf_counter()-before)
        g.require(a['decision']=='proposal','online proposal declined')
        p=build(obs,a,env.max_steps)
        audit['committed']=True; audit['feedback']=[]
        native=g.detect
        def capture(view):
            c=view.camera
            label='feedback_'+str(env.steps)
            for k,v in [('rgb',c.rgb),('depth',c.depth),('K',c.K),('T',c.T)]:
                frames[label+'_'+k]=np.array(v,copy=True)
            return native(view)
        with patch.object(g,'detect',capture):g.execute(servo,p,audit)
        return 'support review',None
    with patch.object(strategy,'dispatch',policy):yield
