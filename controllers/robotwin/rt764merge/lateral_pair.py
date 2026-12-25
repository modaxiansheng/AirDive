"""Side-on approach and independent two-handed lift from the public head RGB-D."""
from dataclasses import dataclass
import re
import numpy as np
from scipy.spatial.transform import Rotation
from airdive.geometry import crop

from airdive.adapters import robotwin
from scripts.twin_eval import Reach
from paired_io import ARMS,Synchronous,action,need,PlanningError


def eligible(text):
    t=' '.join(re.findall('[a-z]+',text.casefold()))
    if len(t)>200 or re.search(r'\b(not|no|never|avoid|one bottle|left arm|right arm|instead|then|first|before|after|later|near|next|pad|dustbin|box|put|place|pour|move|pass|transfer|handover|lift up only|drop|release|turn|lid|or|except|stack|on top|push|press|block|vial|third|without)\b',t):return False
    if re.search(r'\b(left|right|only|last|sequentially|sequential|farther|closer|subsequently|followed|next|than|neither|either|single|prior)\b',t):return False
    if not re.search(r'\b(grasp|grabs?|pick|hold|catch|lift|take|one arm for|use separate arms)\b',t):return False
    if not re.search(r'\b(at once|in parallel|simultaneously|both|together|each|one arm|one hand|separate arms)\b',t):return False
    nouns=re.findall(r'\b(bottle|container)\b',t)
    joined=re.search(r'\b(and|other arm|other hand|the other)\b',t)
    return bool(len(nouns)==2 and 'bottle' in nouns and joined)

@dataclass
class Path:
    tips:np.ndarray
    pre:np.ndarray
    yaw:np.ndarray
    ceiling:np.ndarray
    matched:list
    evidence:dict

def plan(obs,checked):
    need(eligible(obs.instruction),'not an unordered two-bottle command')
    rows,cloud=checked
    need(len(rows)==2 and {r['arm'] for r in rows}==set(ARMS),'need one verified grip per arm')
    selected=sorted(rows,key=lambda r:ARMS.index(r['arm']))
    votes=np.array([r['votes']for r in selected])
    colors={}
    for idx,name in enumerate(('red','green')):
        if not re.search(r'\b'+name+r'\b',obs.instruction.casefold()):continue
        ids=np.flatnonzero((votes[:,idx]>=20)&(votes[:,idx]>votes[:,1-idx]))
        need(len(ids)==1,'unresolved '+name)
        colors[name]=int(ids[0])
    warm=np.asarray([r['warm']for r in selected])
    for idx,name in enumerate(('yellow','orange')):
        if name not in re.findall('[a-z]+',obs.instruction.casefold()):continue
        ids=np.flatnonzero((warm[:,idx]>=20)&(warm[:,idx]>warm[:,1-idx]))
        need(len(ids)==1,'unresolved '+name)
        colors[name]=int(ids[0])
    need(len(set(colors.values()))==len(colors),'one object for two references')
    tips=np.asarray([r['tip'] for r in selected],float);pre=np.asarray([r['pre'] for r in selected],float)
    yaws=np.asarray([r['yaw'] for r in selected],float)
    diameter=np.asarray([r['diameter_mm'] for r in selected])*.001
    need(np.all((diameter>=.024)&(diameter<=.072)),'diameter range')
    q=np.array([obs.arms[a].xyz for a in ARMS])
    heights=np.maximum(q[:,2],pre[:,2]+.072)
    above=pre.copy();above[:,2]=heights
    margins=[]
    for i in range(2):
        ing=np.array([np.cos(yaws[i]),np.sin(yaws[i]),0.])
        # Check each tip and wrist throughout overhead motion and descent.
        marks=[]
        for s,e in ((q[i],above[i]),(above[i],pre[i])):
            for f in np.linspace(0.,1.,9):
                point=s*(1-f)+f*e
                for t in np.linspace(0,robotwin._PAD,5):
                    marks.append(point-t*ing)
        marks=np.asarray(marks)
        band=np.all((cloud[:,:2]>=marks[:,:2].min(0)-.06)&(cloud[:,:2]<=marks[:,:2].max(0)+.06),axis=1)
        possible=cloud[band&(cloud[:,2]>=obs.table_z+.013)]
        margin=1.
        if len(possible):
            from scipy.spatial import cKDTree
            d,index=cKDTree(possible).query(marks,k=1)
            margin=float(np.min(d))
        margins.append(margin)
        need(margin>=.055,'overhead obstacle')
    return Path(tips,pre,yaws,above,selected,dict(assignment=colors,overhead_m=margins,diameters=diameter.tolist()))

def commands(route,arms,step_limit=400):
    """Yields a single 16D action request at a time; no second segment absent fresh feedback."""
    tips,pre,yaw,above=route.tips,route.pre,route.yaw,route.ceiling
    closed=None
    spent=0
    goalset=[('above',above,1.,1),('pre',pre,1.,1),('enter',tips,1.,1),('grasp',tips,0.,3)]
    goalset+=[('lift'+str(j),tips+[0,0,d],0.,1)for j,d in enumerate((.028,.06,.097,.13))]
    for name,goal,grip,dwell in goalset:
        previous=None
        for it in range(7):
            current=np.asarray([arms[a].xyz for a in ARMS]);opening=np.array([arms[a].opening for a in ARMS])
            need(current.shape==(2,3) and np.isfinite(current).all() and np.isfinite(opening).all(),'no feedback')
            if grip:need(np.all(opening>.94)and closed is None,'loaded pre-contact')
            need(spent<step_limit and spent<400,'step budget')
            remaining=np.linalg.norm(goal-current,axis=1)
            point=current+(goal-current)*min(1.,.115/max(.0001,max(remaining)))
            need(point[0,0]<-.075 and point[1,0]>.075,'crossing hands')
            target=Synchronous(tuple(Reach(a,p,grip,float(y),np.pi/2,float(y))for a,p,y in zip(ARMS,point,yaw)))
            arms=yield name,target
            spent+=1
            if arms is None:return
            observed=np.asarray([arms[a].xyz for a in ARMS]);width=np.array([arms[a].opening for a in ARMS])
            need(np.isfinite(width).all() and np.all((width>=0)&(width<=1)) and np.isfinite(observed).all(),'invalid feedback')
            err=np.linalg.norm(observed-point,axis=1)
            need(max(err)<=.016,'lateral stall')
            if closed is not None:
                need(np.all((width>.04)&(width<.95)) and max(abs(width-closed))<=.06,'lost hold')
            if max(np.linalg.norm(observed-goal,axis=1))<.007 and it+1>=dwell:
                if name=='grasp':
                    need(previous is not None and np.all((width>.04)&(width<.95)) and
                         np.all((previous>.04)&(previous<.95)) and max(abs(previous-width))<.04,'empty or unstable closure')
                    closed=width.copy()
                break
            previous=width
        else:raise PlanningError('no convergence')

def command16(request,poses,grips):
    cmd=action(request,poses,grips).reshape(2,8)
    for t,v in zip(request.hands,cmd,strict=True):
        orientation=Rotation.from_quat(np.roll(v[3:7],-1)).as_matrix()
        aim=np.array([np.cos(t.direction),np.sin(t.direction),0.])
        need(np.linalg.norm(orientation[:,0]-aim)<1e-6 and abs(orientation[2,1])<1e-6,'jaw axis')
        need(abs(t.opening-v[7])<1e-6 and np.linalg.norm(robotwin._pinch(v)-t.xyz)<1e-5,'mapper error')
    need(cmd[0,0]<-.075 and cmd[1,0]>.075 and np.all(abs(cmd[:,1])<=.36),'wrist corridor')
    return cmd.ravel()
