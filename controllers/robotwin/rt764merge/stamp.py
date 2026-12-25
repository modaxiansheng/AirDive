import prepare
"""Separate an instruction's colored transfer surface from the held object."""
import re
from dataclasses import dataclass
import cv2
import numpy as np
from airdive.planner import PlanningError
def need(k,c):
    if not k:raise PlanningError(c)
HUES={'gray':(0,180),'red':(0,10),'maroon':(0,10),'orange':(15,9),'brown':(15,10),
      'yellow':(30,8),'green':(60,12),'cyan':(90,12),'blue':(120,12),
      'purple':(150,16),'magenta':(150,12)}
def seal_request(text):
    s=' '.join(re.findall('[a-z]+',text.lower()))
    if len(s)>250 or re.search(r'\b(not|two|instead|perhaps|both|or|neither|other|rotate|flip|repeat)\b',s):return
    if not re.search(r'\b(grab|lift|pick|place|hold)\b',s)or len(re.findall(r'\bseal\b',s))!=1:return
    names=re.findall(r'\b(?:stamp|press|for|onto|on)(?: on| onto)? (?:the )?('+'|'.join(HUES)+r')\b',s)
    arms=re.findall(r'\b(left|right) (?:hand|arm)\b',s)
    if len(names)!=1 or len(arms)>1:return
    return names[0],tuple(arms)
def request(text):
    item=seal_request(text)
    if item:return 'seal',*item
    s=' '.join(re.findall('[a-z]+',text.lower()))
    if len(s)>250 or re.search(r'\b(not|no|two|instead|perhaps|both|or|neither|other|repeat|behind|without|away|roll|sideways)\b',s):return
    if len(re.findall(r'\bmouse\b',s))!=1 or len(re.findall(r'\bmat\b',s))!=1:return
    if not re.search(r'\b(grab|lift|pick|place|hold)\b',s):return
    goal=re.findall(r'\b(?:on|onto)(?: the)? ('+'|'.join(HUES)+r') mat\b',s)
    hands=re.findall(r'\b(left|right) (?:hand|arm)\b',s)
    if len(goal)==1 and len(hands)<=1:return 'mouse',goal[0],tuple(hands)
@dataclass
class Mark:
    xy:np.ndarray
    quad:np.ndarray
    mask:np.ndarray
    w:float
    h:float
def locate(rgb,name,kind):
    need(name in HUES,'unsupported target color')
    hue,width=HUES[name]
    H,W=rgb.shape[:2]
    h,s,v=[a.astype(float)for a in cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))]
    angle=np.abs((h-hue+90)%180-90)
    sat=70 if name in ('brown','maroon')else 125
    mask=(angle<width)&(s>sat)&(v>45)
    if name=='gray':mask=(v>75)&(v<212)&(s<28)
    if name in ('purple','brown','maroon'):mask&=v<218
    if name in ('magenta','orange','red'):mask&=v>148
    cnts,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for c in cnts:
        size=cv2.contourArea(c)
        if not .0035*H*W<size<.055*H*W:continue
        pts=cv2.approxPolyDP(c,.047*cv2.arcLength(c,True),True)
        if len(pts)!=4 or not cv2.isContourConvex(pts):continue
        q=pts.reshape(-1,2).astype(float)
        if min(q.min(),W-q[:,0].max(),H-q[:,1].max())<2:continue
        edges=np.roll(q,1,axis=0)-q
        widths=np.linalg.norm(edges,axis=1)
        ratio=min(widths)/max(widths)
        if kind=='mouse' and not .38<ratio<.78:continue
        if kind=='seal' and not .62<ratio:continue
        unit=edges/widths[:,None]
        if np.max(abs((unit*np.roll(unit,1,axis=0)).sum(axis=1)))>.45:continue
        if size/(widths.mean()**2)<.79:continue
        fill=np.zeros(mask.shape,np.uint8)
        cv2.fillConvexPoly(fill,np.int32(q),1)
        keep=cv2.erode(fill,np.ones((3,3),np.uint8)).astype(bool)
        if np.mean(mask[keep])<.95 or np.max(np.std(rgb[keep],axis=0))>17:continue
        candidates.append(Mark(q.mean(axis=0),q,keep,float(np.ptp(q[:,0])),float(np.ptp(q[:,1]))))
    need(len(candidates)==1,'missing or ambiguous colored patch')
    return candidates[0]

def proposal(obs,box):
    """A visible, flat destination and a separately grounded solid object."""
    from airdive.geometry import crop
    from scripts import twin_table as table,twin_eval as twin
    import surface559 as surf,compose559 as comp
    import os
    spec=request(obs.instruction);need(spec,'ambiguous transfer')
    kind,color,hands=spec
    mark=locate(obs.camera.rgb,color,kind)
    need(box is not None,'no item region')
    H,W=obs.camera.rgb.shape[:2]
    x,y,xx,yy=np.asarray(box,dtype=float)*np.array([W,H,W,H])*.001
    need(0<x<xx<W-1 and 0<y<yy<H-1,'truncated proposal')
    need(not (x<=mark.xy[0]<=xx and y<=mark.xy[1]<=yy),'source contains destination')
    need(obs.camera.depth is not None,'no aligned depth')
    pts,valid=crop(obs.camera,(0,0,1000,1000))
    need(np.mean(valid[mark.mask])>=.97,'patch lacks depth')
    patch=pts[valid&mark.mask]
    goal=np.mean(patch[:,:2],axis=0)
    pos=np.median(patch[:,2]);height=float(pos-obs.table_z)
    need(-.003<height<.014 and np.quantile(abs(patch[:,2]-pos),.99)<.003,'not a flat mark')
    vals,axes=np.linalg.eigh(np.cov(patch[:,:2].T))
    spread=np.sqrt(vals)
    ratio=spread[0]/spread[1]
    need(.009<spread[0] and spread[1]<.065 and (ratio>.77 if kind=='seal'else .31<ratio<.72),'unsupported destination geometry')
    axis=axes[:,1]
    candidates=[]
    for item in table.scene(obs,table.Intent('object',None,'')):
        a,b=item.size
        if not (comp.complete(item)and len(item.points)>=65):continue
        if kind=='seal'and not (.017<a<=b<.077 and b<=1.5*a and .022<item.height<.128):continue
        if kind=='mouse'and not (.026<a<.075 and 1.17*a<b<.135 and .011<item.height<.065):continue
        if np.linalg.norm(item.cap-item.xy)>.015 or twin.overlap(item.box,box)<.44:continue
        if np.linalg.norm(item.xy-goal)<.065:continue
        candidates.append(item)
    need(len(candidates)==1,'missing or ambiguous grounded stamp')
    src=candidates[0]
    radius=float(np.linalg.norm(src.size)/2+.004)
    if kind=='mouse':
        need(src.size[0] < 3.62*spread[0] and src.size[1] < 3.62*spread[1],'undersized destination')
        need(surf.planar(pts[valid],obs.table_z,goal,.51*src.size[0],height),'not a supported placement')
    else:need(surf.planar(pts[valid],obs.table_z,goal,radius,height),'not a supported placement')
    _,high,yaw,pinch=table.grasp(obs,'object',src,None)
    need(np.linalg.norm(high[:2]-src.xy)<.012,'uncertain grasp offset')
    if 'RTROOT'not in os.environ:os.environ['RTROOT']=os.environ['ROBOTWIN_ROOT']
    import reach620
    geom=prepare.geometry();choices=[]
    turn=float((np.arctan2(axis[1],axis[0])-src.yaw+np.pi/2)%np.pi-np.pi/2) if kind=='mouse'else 0.
    R=np.array([[np.cos(turn),-np.sin(turn)],[np.sin(turn),np.cos(turn)]])
    for h in hands or ('left','right'):
        pose=(h,high,yaw,pinch)
        way=surf.waypoints(obs,src,pose,goal,height)
        for point in way[3:]:point[:2]=goal+R@(high[:2]-src.xy)
        try:
            for point in way:comp.bind_arm(obs,point,h)
        except PlanningError:continue
        checks=[geom.verify(h,reach620.Target(point,yaw+(turn if j>=3 else 0.)))for j,point in enumerate(way)]
        if not all(c and c['clear']for c in checks):continue
        other=valid&(pts[:,:,2]>obs.table_z+.014)&(np.linalg.norm(pts[:,:,:2]-src.xy,axis=2)>radius)
        obstacles=pts[other]
        for a,b in [(way[2],way[3]),(way[3],way[4])]:
            dv=b[:2]-a[:2]
            f=np.clip((obstacles[:,:2]-a[:2])@dv/max(1.e-12,dv@dv),0.,1.)
            projected=a[None,:]+(b-a)*f[:,None]
            swept=np.linalg.norm(obstacles[:,:2]-projected[:,:2],axis=1)<max(radius+.015,.059)
            if np.any(swept&(obstacles[:,2]>projected[:,2]-pinch-.012)):break
        else:
            gap=float(min(min(c['margins'])for c in checks))
            choices.append((gap,h,pose,way))
    need(choices,'no arm with verified route')
    gap,hand,pose,way=max(choices,key=lambda a:a[0])
    return dict(source=src.xy.tolist(),goal=goal.tolist(),turn=turn,plate_color=color,quad=mark.quad.tolist(),height=height,
                arm=hand,path=[p.tolist()for p in way],margin=gap),src,pose

def execute(obs,servo,detail,box):
    from scripts import twin_table as table
    plan,src,pose=proposal(obs,box)
    detail.update(plan)
    table.hover(servo,pose)
    if not servo.done:table.transfer(obs,servo,src,pose,np.asarray(plan['goal']),plan['height'],rotation=plan['turn'],clear_extra=src.height)
    if not servo.done:need(all(a.opening>.9 for a in servo.env.proprio().values()),'not released')
    return plan
