"""Arm-pair feasibility. All inputs are world points, instructions, the nominal CAD or calibrated sensors."""
from dataclasses import dataclass
import re
import numpy as np
from scipy.spatial.transform import Rotation
from bounds619 import Bound
from verify import Kinematics,arm,base
from solve import Analytic

HANDS=('left','right')
@dataclass(frozen=True)
class Target:
    xyz:np.ndarray
    yaw:float
    @classmethod
    def from_cmd(cls,cmd):return cls(np.asarray(cmd['xyz'],float),float(cmd['yaw']))

def normalize(text):return ' '.join(re.findall(r"[a-z]+(?:-[a-z]+)?",text.lower()))
def instruction(text):
    s=normalize(text)
    names=set(re.findall(r'\b(left|right) (?:hand|arm)\b',s))
    if len(names)>1 or re.search(r'\b(simultaneously|both|separate arms|at once|handover|hand over|another arm|other arm|each arm|without|never|not|while|together|dual)\b',s):return 'multi'
    if names:return next(iter(names))
    if re.search(r'\b(hand|hands|arm|arms)\b',s):return 'ambiguous'
    return 'free'
def simple(text):
    s=normalize(text)
    if re.search(r'\b(pour|dump|flip|throw|shake|upright|hold|push|pull|press|turn|swing|tip|rotate|squeeze|both|all|stack|drain|outward|away)\b',s):return False
    return bool(re.search(r'\b(set|put|place|drop|transfer|move|position|lay|relocate)\b',s)and re.search(r'\b(in|into|onto|on|to|over|at|near|inside|above)\b',s))

class Geometry:
    def __init__(self):
        self.limits={h:Bound.load(arm.chain(base,p))for h,p in zip(HANDS,['fl','fr'])}
        self.models={h:Analytic(Kinematics(h))for h in HANDS}
        self.memo={}
    def slack(self,hand,target,angles=(0.,.27,.54)):
        return float(max(self.limits[hand].slack(target.xyz,x)for x in angles))
    def estimate(self,hand,source,receiver):
        return dict(source=min(self.slack(hand,q)for q in source),
                    receiver=min(self.slack(hand,q)for q in receiver))
    def verify(self,hand,target,tilt=0.,az=0.):
        k=(hand,*target.xyz,target.yaw,tilt,az)
        if k in self.memo:return self.memo[k]
        if self.slack(hand,target,(tilt,))<=.002:return None
        # Output minimum over the two equivalent gripper orientations, not their maximum.
        pitch=Rotation.from_rotvec([tilt*np.sin(az),-tilt*np.cos(az),0.])
        margins=[];counts=[]
        for yaw in [target.yaw,target.yaw+np.pi]:
            rot=pitch*Rotation.from_euler('ZY',[yaw,np.pi/2])
            vec=np.r_[target.xyz-arm.PAD*rot.as_matrix()[:,0],np.roll(rot.as_quat(),1)]
            choices=[x['gap']['end']for x in self.models[hand].solve(vec)if x['success']]
            margins.append(max(choices,default=None));counts.append(len(choices))
        answer=dict(margins=margins,count=counts,clear=all(v is not None and v>.002 for v in margins))
        self.memo[k]=answer
        return answer
    def verify_line(self,hand,targets):
        # Tilt is constant in world coordinates during a lift and transport.
        # Keeping rotation fixed across lifted objects is intentionally conservative.
        xy=np.asarray(targets[0].xyz[:2])-self.limits[hand].model.centre[:2]
        uv=np.asarray(targets[-1].xyz[:2])-self.limits[hand].model.centre[:2]
        directions=[float(np.arctan2(v[1],v[0]))for v in (xy,uv,xy+uv)]
        tried=0
        for angle in (0.,.27,.54):
            for az in directions if angle else (0.,):
                tried+=1;slacks=[]
                for t in targets:
                    result=self.verify(hand,t,angle,az)
                    if result is None or not result['clear']:break
                    slacks.append(min(result['margins']))
                if len(slacks)==len(targets):
                    return dict(pass_end=True,attempts=tried,angle=angle,az=az,minimum=min(slacks))
        return dict(pass_end=False,attempts=tried)
    def review(self,text,hand,source,receiver,tolerance,angles):
        assert hand in HANDS and source and receiver
        other=HANDS[1-HANDS.index(hand)]
        expected=instruction(text)
        scores={a:self.estimate(a,source,receiver)for a in HANDS}
        margin=self.slack(hand,receiver[0],angles)
        report=dict(expected=expected,primitive=simple(text),active=hand,other=other,old=margin,score=scores)
        if margin>=-tolerance:return dict(report,decision='as_is')
        candidates=[]
        for a in (hand,other):
            if min(scores[a].values())>.002:
                result=self.verify_line(a,[*source,*receiver])
                report[a+'_end']=result
                if result['pass_end']:candidates.append(a)
        report['relay_bound']=bool(scores[hand]['source']>.002 and scores[other]['receiver']>.002)
        if expected not in ('free',hand):return dict(report,decision='restricted')
        if not report['primitive']:return dict(report,decision='no_primitive')
        if hand in candidates:return dict(report,decision='adjust_lean')
        if expected=='free'and other in candidates:return dict(report,decision='switch')
        if expected=='free'and report['relay_bound']:return dict(report,decision='check_relay')
        return dict(report,decision='no_proposal')
