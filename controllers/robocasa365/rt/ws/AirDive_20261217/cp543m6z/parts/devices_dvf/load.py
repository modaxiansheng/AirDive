"""Load compensation between an older controller and the robot. Uses commands and proprioception only.
Those controllers send a position offset proportional to the remaining error. Against a stuck rack, a stiff hinge or a spout the
offset is too small to move anything and they report 'blocked'. Here the offset grows while the hand does not follow, up to the
largest legal command, and returns to normal as soon as it moves. Free motion is unchanged."""
import numpy as np
from depth import hand
RESPONSE=.05*.27          # metres per step of a unit command in free space, measured on development traces
class Load:
    def __init__(self,send,frame,top=5.):
        self.send,self.s,self.top,self.g,self.log=send,frame,top,1.,[];self.slow=0
    def __call__(self,cmd,stage):
        c={k:np.array(v,float)for k,v in cmd.items()};e=c['action.end_effector_position'];n=float(np.linalg.norm(e));arm=float(c['action.control_mode'][0])<.5 and stage not in('outside','enter','cross','behind')      # free crossings need no extra force
        if arm and n>.04 and self.g>1.:c['action.end_effector_position']=e*min(self.g,1./max(np.abs(e).max(),1e-9)) if np.abs(e).max()>0 else e
        else:
            if not arm:self.g=1.;self.slow=0
        done,s=self.send(c,stage)
        if arm and n>.04:
            move=float((hand(s)-hand(self.s))@e/n);want=n*RESPONSE
            self.slow=self.slow+1 if move<.3*want else 0
            if self.slow>=3:self.g=min(self.top,self.g*1.25)
            elif move>.7*want:self.g=max(1.,self.g*.75)
            if self.g>1.5 and(not self.log or self.log[-1][0]!=stage):self.log.append([stage,0,1.])
            if self.g>1.5:self.log[-1][1]+=1;self.log[-1][2]=round(max(self.log[-1][2],self.g),2)
        self.s=s;return done,s
