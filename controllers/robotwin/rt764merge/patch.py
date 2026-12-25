"""Flat coloured targets: one detector for stamp marks, mouse mats, stapler mats and pill-bottle pads.

candidates(obs, text) returns every flat, single-coloured, four-sided patch on the table, best first. It needs one public
RGB-D image, the calibration and the sentence. install() puts it behind three routes of the base program:

  marked  (stamp, mouse)       the base proposal runs first and is used unchanged whenever it does not refuse
  place   (pill bottle on pad) the base choice of bottle and pad is kept when there is one, the motion is new (see bottle_plan)
  parse   (pill bottle)        "for pills or liquid" describes the bottle, so its "or" no longer sends the sentence elsewhere

Every other sentence takes the base code path. No model call is added.
"""
import os,re,sys
from contextlib import contextmanager
from dataclasses import dataclass,field
from types import SimpleNamespace
import cv2
import numpy as np
from airdive.geometry import crop
from airdive.planner import PlanningError

def need(ok,why):
    if not ok:raise PlanningError(why)

# --------------------------------------------------------------------------------------------- detector
# Ordinary colour names as RGB. Only the direction of the colour and its rough brightness are compared.
COLOURS={'red':(255,0,0),'green':(0,255,0),'blue':(0,0,255),'yellow':(255,255,0),'cyan':(0,255,255),'magenta':(255,0,255),
    'black':(15,15,15),'gray':(128,128,128),'white':(245,245,245),'silver':(192,192,192),'orange':(255,150,0),'purple':(128,0,128),
    'brown':(150,75,0),'pink':(255,170,185),'maroon':(128,0,0),'navy':(0,0,128),'teal':(0,128,128),'olive':(128,128,0),
    'lime':(150,255,0),'beige':(245,235,215),'tan':(210,180,140),'coral':(255,127,80),'turquoise':(64,224,208),'indigo':(75,0,130)}
ALIAS={'grey':'gray','violet':'purple','golden':'yellow'}
WORDS='|'.join([*COLOURS,*ALIAS])
TARGET=r'(?:mat|pad|mark|patch|square|area|surface|sheet|paper|card)'
# Physical limits of a patch that can carry a hand-sized object. Metres.
SHORT,LONG,THICK=.040,.34,.006

@dataclass
class Patch:
    box:tuple              # 0..1000, like every other region of the program
    xy:np.ndarray          # centre on the table
    size:np.ndarray        # short, long
    yaw:float              # direction of the long side
    height:float           # above the table
    colour:np.ndarray      # median RGB
    mask:np.ndarray
    score:float=0.
    match:float=0.         # agreement with the colour word, 0.5 when there is none
    square:float=0.        # filled share of the smallest rectangle on the table: 1 rectangle, .785 disc
    raised:bool=False      # a separate thin layer in the depth image
    whole:bool=True        # does not touch the image border
    seen_by:tuple=()
    points:np.ndarray=field(default=None,repr=False)
    def region(self):
        """The same patch as a twin_table.Region, ready for resolve() and transfer()."""
        from scripts import twin_table as table
        return table.Region(self.box,self.xy.copy(),self.xy.copy(),max(.0005,self.height),self.size.copy(),self.yaw,0.,self.colour,self.points)

def colour_word(text):
    """Colour of the target. The word next to the noun wins, then a colour that ends the sentence ("press onto Orange")."""
    s=' '.join(re.findall('[a-z]+',(text or'').lower()))
    hit=re.findall(r'\b('+WORDS+r')(?: colou?red)? '+TARGET+r'\b',s)or re.findall(r'\b(?:on|onto|for|to|press|stamp)(?: the)? ('+WORDS+r')(?: colou?red)?(?=$| after| before| using| with)',s)
    if len(set(hit))!=1:return None
    return ALIAS.get(hit[0],hit[0])

def agreement(rgb,name):
    """0..1. Hue for coloured words, lack of it for gray ones. Brightness only separates words of equal hue (red/maroon)."""
    if name is None:return .5
    def parts(c):
        c=np.asarray(c,float);v=c.max();s=(v-c.min())/max(v,1.)
        h=cv2.cvtColor(np.uint8([[np.clip(c,0,255)]]),cv2.COLOR_RGB2HSV)[0,0,0]*2.
        return h,s,v/255.
    h,s,v=parts(rgb);h0,s0,v0=parts(COLOURS[name])
    light=np.exp(-((v-v0)/.55)**2)
    if s0<.15:                            # black, gray, silver, white
        return float(np.exp(-(s/.28)**2)*np.exp(-((v-v0)/(.30 if name in('black','white')else .45))**2))
    dh=abs((h-h0+180)%360-180)
    return float(np.exp(-(dh/22.)**2)*min(1.,s/(.6*s0))*(.35+.65*light))

def proposals(rgb,cloud,ok,table_z,name):
    """Three independent ways to see a patch: a thin raised layer, an evenly coloured area, the named colour."""
    z=cloud[...,2]-table_z;flat=ok&(z>-.003)&(z<THICK)
    yield 'height',flat&(z>.0004)
    a=rgb.astype(np.int16);d=np.zeros(z.shape,np.int16)
    # Relative colour, so that the shadow of an arm does not cut a mat in two.
    peak=np.maximum(a.max(2),1)[...,None];c=(a*255//peak)*(peak[...,0]>50)[...,None]
    e=np.zeros(z.shape,np.int16)
    for ax in(0,1):
        for src,out,lim in((a,d,None),(c,e,None)):
            g=np.abs(np.diff(src,axis=ax)).max(2)
            i=[slice(None)]*2;j=[slice(None)]*2;i[ax]=slice(1,None);j[ax]=slice(None,-1)
            out[tuple(i)]=np.maximum(out[tuple(i)],g);out[tuple(j)]=np.maximum(out[tuple(j)],g)
    yield 'even',flat&(d<9)
    yield 'even',flat&(e<14)&(peak[...,0]>50)
    if name is not None:
        ref=np.asarray(COLOURS[name],float)
        if (ref.max()-ref.min())/ref.max()>=.15:
            hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV).astype(float)
            hue=cv2.cvtColor(np.uint8([[ref]]),cv2.COLOR_RGB2HSV)[0,0,0]
            yield 'word',flat&(np.abs((hsv[...,0]-hue+90)%180-90)<11)&(hsv[...,1]>90)&(hsv[...,2]>30)

def measure(mask,rgb,cloud,table_z):
    """One connected area to a rectangle on the table, or None."""
    H,W=mask.shape
    n,lab,stat,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=4)
    for k in np.flatnonzero(stat[:,4]>=90):
        if k==0 or stat[k,4]>.25*H*W:continue
        use=lab==k;x,y,w,h,_=stat[k]
        z=cloud[...,2];mid=np.median(z[use])
        use&=np.abs(z-mid)<.0012           # a neighbour's foot in the same height band is not the patch
        if use.sum()<90:continue
        use=cv2.morphologyEx(use.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        m,l2,s2,_=cv2.connectedComponentsWithStats(use,connectivity=4)
        if m<2:continue
        i=1+s2[1:,4].argmax();use=(l2==i).astype(np.uint8);x,y,w,h,_=s2[i]
        cs,_=cv2.findContours(use,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        full=np.zeros_like(use);cv2.drawContours(full,cs,-1,1,-1)       # shadows and prints inside belong to it
        if use.sum()<.72*full.sum():continue
        pix=cv2.contourArea(cv2.convexHull(max(cs,key=len)))
        solid=float(full.sum()/max(1.,pix+.5*len(max(cs,key=len))))
        q=cloud[use.astype(bool)];p=np.ascontiguousarray(q[:,:2],dtype=np.float32)
        xy,span,ang=cv2.minAreaRect(p);size=np.sort(span).astype(float)
        if not(SHORT<=size[0]and size[1]<=LONG and size[1]<=4.5*size[0]):continue
        rect=float(cv2.contourArea(cv2.convexHull(p))/(size[0]*size[1]))
        inner=cv2.erode(use,np.ones((3,3),np.uint8)).astype(bool)
        if inner.sum()<40 or rect<.86 or solid<.86:continue
        px=rgb[inner].astype(float);colour=np.median(px,axis=0)
        rel=px/np.maximum(px.max(1,keepdims=True),1.);bright=px.max(1)>40
        spread=float(np.median(np.abs(rel[bright]-np.median(rel[bright],axis=0)).max(1)))if bright.sum()>20 else 0.
        if spread>.10:continue
        # The pixel centres miss half a pixel on every side.
        pitch=float(np.sqrt(size[0]*size[1]*rect/max(1,use.sum())))
        yaw=float(np.deg2rad(ang)-(np.pi/2 if span[0]<span[1]else 0.))
        yield Patch(tuple(float(v)for v in np.array([x,y,x+w,y+h])*1000/[W,H,W,H]),np.asarray(xy,float),size+pitch,yaw,
            float(max(0.,mid-table_z)),colour,use.astype(bool),square=rect*min(1.,solid/.97),whole=bool(x>1 and y>1 and x+w<W-1 and y+h<H-1),points=q)

def candidates(obs,text=None,*,colour='auto',shape=None,min_size=None):
    """Flat single-coloured four-sided patches, best first.

    text    sentence that names the colour; obs.instruction when omitted
    colour  a colour name, None to ignore colour, 'auto' to read it from the sentence
    shape   (short, long) in metres when the task says what the patch must look like, else None
    min_size (short, long) in metres of what has to fit on it, else None"""
    name=colour_word(text if text is not None else obs.instruction)if colour=='auto'else ALIAS.get(colour,colour)
    if name is not None and name not in COLOURS:name=None
    cloud,ok=crop(obs.camera,(0,0,1000,1000));rgb=obs.camera.rgb
    found=[]
    from scripts import twin_eval as twin
    for how,mask in proposals(rgb,cloud,ok,obs.table_z,name):
        for p in measure(mask,rgb,cloud,obs.table_z):
            same=next((q for q in found if twin.overlap(p.box,q.box)>.6 and np.linalg.norm(p.xy-q.xy)<.02),None)
            if same is None:p.seen_by=(how,);found.append(p)
            elif how not in same.seen_by:same.seen_by+=(how,)
    for p in found:
        p.raised='height'in p.seen_by and p.height>=.0004
        p.match=agreement(p.colour,name)
        s=2.*p.match+(p.square-.86)/.14+(.8 if p.raised else 0.)+.2*(len(p.seen_by)-1)-(0. if p.whole else .6)
        if shape is not None:s-=1.2*float(np.abs(np.log(p.size/np.asarray(shape,float))).max())
        if min_size is not None:s-=8.*float(np.maximum(0.,np.asarray(min_size,float)-p.size).max()/.02)
        p.score=float(s)
    return sorted(found,key=lambda p:-p.score)

def target(obs,text=None,**kw):
    """The best patch, or a refusal. A wrong colour is worse than no patch, so a named colour must agree."""
    rank=candidates(obs,text,**kw)
    need(rank,'no flat patch')
    return rank[0],rank

# --------------------------------------------------------------------------------------------- things to put on it
# Usual outer sizes (short, long, height) of the two object kinds. Limits as in stamp.py but wider; the jaws open .095 m.
KIND={'seal':dict(like=(.036,.042,.062),low=(.014,.016,.020),high=(.080,.080,.135),long=1.6),
      'mouse':dict(like=(.058,.098,.034),low=(.026,.045,.011),high=(.085,.150,.068),long=3.4)}

def known(box):return box is not None and not(box[0]<=1 and box[1]<=1 and box[2]>=999 and box[3]>=999)

def sources(obs,kind,goal,box):
    """Every object of the right size, best first. The model box is evidence, not a condition."""
    from scripts import twin_table as table,twin_eval as twin
    import islands
    k=KIND[kind];rows=[]
    parts=list(table.scene(obs,table.Intent('object',None,'')))
    # Objects that touch in the image are one component there. Split them at jumps in depth.
    for v in islands.components(obs,(0,0,1000,1000)):
        if not any(np.linalg.norm(v.xy-p.xy)<.008 and abs(v.height-p.height)<.008 for p in parts):parts.append(v)
    for p in parts:
        a,b=p.size;s=np.array([a,b,p.height])
        if p.points is None or len(p.points)<50 or np.any(s<k['low'])or np.any(s>k['high'])or b>k['long']*a:continue
        if np.linalg.norm(p.xy-goal.xy)<.030:continue       # it already covers the mark, or is the mark
        x,y,u,v=p.box;edge=min(x,y,1000-u,1000-v)<=1
        score=-.9*float(np.abs(np.log(s/k['like'])).sum())-(1.5 if edge else 0.)
        if known(box):
            cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
            score+=2.4*twin.overlap(p.box,box)+(.8 if x<=cx<=u and y<=cy<=v else 0.)
        reach=min(np.linalg.norm(arm.xyz[:2]-p.xy)for arm in obs.arms.values())
        score-=3.*max(0.,reach-.42)                         # both wrists stop near half a metre
        rows.append((float(score),p))
    return sorted(rows,key=lambda r:-r[0])

# --------------------------------------------------------------------------------------------- reach
# Hand geometry from the public robot description: the finger joints sit .08457 m from the wrist, the grip point .148 m,
# so .0635 m of finger lies between the grip point and the palm. Two recorded lowerings stopped with .066 m left.
PALM=.0635
DEPTH=.050
def model():
    if'RTROOT'not in os.environ:os.environ['RTROOT']=os.environ['ROBOTWIN_ROOT']
    import prepare
    return prepare.geometry()

def reachable(geom,hand,points,yaws,tilt=0.,az=0.,both=True):
    """Smallest self-clearance along the way, or None. The jaws may arrive in either of two half-turned poses: both must
    be possible, or with both=False at least one at every point."""
    import reach620
    worst=9.
    for p,y in zip(points,yaws):
        r=geom.verify(hand,reach620.Target(np.asarray(p,float),float(y)),tilt,az)
        good=[m for m in r['margins']if m is not None and m>.002]if r else[]
        if len(good)<(2 if both else 1):return None
        worst=min(worst,min(good)if both else max(good))
    return float(worst)

def azimuth(geom,hand,a,b):
    """Common lean direction for both ends of a transfer, away from the shoulder."""
    c=geom.limits[hand].model.centre[:2];v=np.asarray(a[:2])-c;w=np.asarray(b[:2])-c
    v=v/np.linalg.norm(v)+w/np.linalg.norm(w);return float(np.arctan2(v[1],v[0]))

def lane(obs,a,b,width,radius):
    """Highest thing between a and b, outside the object itself. Above the table."""
    cloud,ok=crop(obs.camera,(0,0,1000,1000));p=cloud[ok];d=b-a
    for arm in obs.arms.values():         # the hands themselves hang into the picture and will not be there
        p=p[(np.linalg.norm(p[:,:2]-arm.xyz[:2],axis=1)>.13)|(p[:,2]<obs.table_z+.10)]
    t=np.clip((p[:,:2]-a)@d/max(1e-9,d@d),0.,1.)
    near=(np.linalg.norm(p[:,:2]-a-t[:,None]*d,axis=1)<width)&(np.linalg.norm(p[:,:2]-a,axis=1)>radius)
    return float(max(0.,np.quantile(p[near,2],.998)-obs.table_z))if near.any()else 0.

def apart(obs,hand,points):
    other=obs.arms['left'if hand=='right'else'right'].xyz
    return all(np.linalg.norm(other-p)>.115 for p in points)

# --------------------------------------------------------------------------------------------- stamp and mouse
def marked_plan(obs,box):
    import stamp
    kind,colour,hands=stamp.request(obs.instruction)
    shape=(.07,.07)if kind=='seal'else(.07,.13)
    goal,rank=target(obs,obs.instruction,shape=shape)
    need(goal.match>.2 or goal.raised,'no patch of the named colour')
    objects=sources(obs,kind,goal,box);need(objects,'no object of the right size')
    geom=model();why='no reachable object'
    for order,(score,src) in enumerate(objects[:3]):
        if order and score<objects[0][0]-1.2:break        # much worse than the first is another kind of thing
        # Both kinds are solid, so always across the middle. table.grasp pinches one wall of anything wider than .081 m.
        high,yaw=src.xy,src.yaw;pinch=max(.009,min(.51*src.height,src.height-.006),src.height-DEPTH)
        turn=float((goal.yaw-src.yaw+np.pi/2)%np.pi-np.pi/2)if kind=='mouse'else 0.
        R=np.array([[np.cos(turn),-np.sin(turn)],[np.sin(turn),np.cos(turn)]])
        end=goal.xy+R@(high[:2]-src.xy);z=obs.table_z;radius=float(np.linalg.norm(src.size)/2+.004)
        top=lane(obs,src.xy,goal.xy,max(radius+.010,.05),radius)
        options=[]
        for both,hand in[(b,h)for b in(True,False)for h in(hands or('left','right'))]:
            if options and not both:break
            az=azimuth(geom,hand,high,end)
            for tilt in(0.,.27,.54):
                for up,over in((.048,.075),(.030,.045)):
                    # The carried object clears everything seen in its lane, the open fingers clear the object.
                    over=max(over,top+.020)
                    way=[np.r_[high[:2],z+src.height+up],np.r_[high[:2],z+pinch],np.r_[high[:2],z+pinch+over],np.r_[end,z+pinch+over],
                         np.r_[end,z+goal.height+pinch+.004],np.r_[end,z+pinch+over]]
                    if not apart(obs,hand,way):continue
                    gap=reachable(geom,hand,way,[yaw]*3+[yaw+turn]*3,tilt,az if tilt else 0.,both)
                    if gap is not None:options.append((tilt,-gap,hand,way,az));break
                if any(o[2]==hand for o in options):break
        if options:
            tilt,gap,hand,way,az=min(options,key=lambda o:o[:3])
            return SimpleNamespace(kind=kind,src=src,goal=goal,hand=hand,way=way,yaw=yaw,turn=turn,tilt=tilt,az=az,colour=colour,
                rank=rank,choices=len(objects),order=order,score=score,margin=-gap)
        why='no arm with verified route'
    raise PlanningError(why)

def carry(servo,plan,detail,ending=.004):
    """Open approach, close, lift, transport, set down, open, leave. Same phases and names as the base transfer."""
    hand,way,yaw=plan.hand,plan.way,plan.yaw;turned=yaw+plan.turn
    servo.lean[hand]=(plan.tilt,plan.az if plan.tilt else 0.)
    servo.move(hand,way[0],1.,yaw,'approach')
    if servo.done:return
    servo.lean[hand]=(plan.tilt,plan.az if plan.tilt else 0.)
    servo.move(hand,way[1],1.,yaw,'lower',tolerance=.004)
    if servo.done:return
    # Close where the hand really is. Repeating a point it could not reach ends the phase after one step, and the
    # recorded lifts of two lost starts then began with the fingers still open.
    here=np.asarray(servo.env.proprio()[hand].xyz,float).copy()
    if np.linalg.norm(here-way[1])<=.004:here=way[1]
    servo.move(hand,here,0.,yaw,'grasp',dwell=3)
    if servo.done:return
    slip=float(here[2]-way[1][2])                    # gripped this much higher on the object than planned
    lift=np.array([0.,0.,max(0.,slip)])
    servo.move(hand,np.r_[here[:2],way[2][2]]+lift,0.,yaw,'lift')
    if servo.done:return
    if servo.env.proprio()[hand].opening<.025:raise PlanningError('empty lift')
    servo.move(hand,way[3]+lift,0.,turned,'transport')
    if servo.done:return
    low=way[4]+[0.,0.,slip]
    servo.move(hand,low,0.,turned,'place',tolerance=.004)
    servo.move(hand,low,1.,turned,'release',dwell=3)
    servo.move(hand,way[5]+lift,1.,turned,'retract')
    detail['patch5'].update(slip_m=slip)

def describe(p):
    return dict(box=[round(v,1)for v in p.box],xy=p.xy.round(4).tolist(),size=p.size.round(4).tolist(),height=round(p.height,5),colour=p.colour.tolist(),
        score=round(p.score,3),match=round(p.match,3),square=round(p.square,3),raised=p.raised,whole=p.whole,seen_by=list(p.seen_by))

def run_marked(obs,servo,detail,visual,refusal):
    plan=marked_plan(obs,visual.source)
    detail['patch5']=dict(route='marked',refused_first=refusal,tilt=plan.tilt,az=plan.az,choices=plan.choices,order=plan.order,
        source_score=plan.score,candidates=[describe(p)for p in plan.rank[:4]])
    detail.update(source=plan.src.xy.tolist(),goal=plan.goal.xy.tolist(),turn=plan.turn,plate_color=plan.colour,height=plan.goal.height,
        arm=plan.hand,path=[p.tolist()for p in plan.way],margin=plan.margin)
    carry(servo,plan,detail)
    if not servo.done:need(all(a.opening>.9 for a in servo.env.proprio().values()),'not released')
    return dict(source=plan.src.xy.tolist(),goal=plan.goal.xy.tolist(),arm=plan.hand)

# --------------------------------------------------------------------------------------------- pill bottle
def upright(obs,box,avoid):
    """Standing bottles, best first, for the case that the base finds none or several."""
    import compose559 as comp,islands
    from scripts import twin_table as table,twin_eval as twin
    rows=[];parts=list(table.scene(obs,table.Intent('bottle',None,'')))
    for v in islands.components(obs,(0,0,1000,1000)):
        if not any(np.linalg.norm(v.xy-p.xy)<.008 and abs(v.height-p.height)<.008 for p in parts):parts.append(v)
    for p in parts:
        if not comp.candidate(p,'bottle')or np.linalg.norm(p.xy-avoid)<.05:continue
        s=2.4*twin.overlap(p.box,box)if known(box)else 0.
        if known(box):
            cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2;s+=.8*(p.box[0]<=cx<=p.box[2]and p.box[1]<=cy<=p.box[3])
        s-=.6*float(np.abs(np.log(np.array([*p.size,p.height])/table.PROFILE['bottle'])).sum())
        s-=3.*max(0.,min(np.linalg.norm(a.xyz[:2]-p.xy)for a in obs.arms.values())-.42)
        rows.append((s,p))
    return sorted(rows,key=lambda r:-r[0])

def bottle_plan(obs,src,goal,hands):
    """Upright bottle to a flat pad.

    Recorded in the first full run: both bottles that reached the pad were .153 m tall and the program aimed .075 m below
    the cap. The palm is .0635 m from the grip point. The hand stopped 9 to 10 mm early, leaned .54 rad, and the lift began
    with open fingers. So: grip at most .050 m below the top, prefer an upright wrist, and if it must lean, turn the jaws so
    that they lean along their own flat faces, which keeps the bottle vertical."""
    geom=model();z=obs.table_z;h=src.height
    pinch=max(.51*h,h-DEPTH);at=.5*(src.xy+src.cap)if np.linalg.norm(src.cap-src.xy)<.012 else src.xy
    radius=float(max(src.size)/2);end=goal.xy.copy()
    top=lane(obs,src.xy,goal.xy,max(radius+.014,.055),radius+.006)
    options=[]
    for both,hand in[(b,h)for b in(True,False)for h in(hands or('left','right'))]:
        if options and not both:break
        az=azimuth(geom,hand,at,end)
        found=None
        for tilt,yaw in((0.,0.),(0.,az),(.27,az),(.54,az)):
            for up,over in((.048,.075),(.030,.045)):
                over=max(over,top+.020)
                way=[np.r_[at,z+h+up],np.r_[at,z+pinch],np.r_[at,z+pinch+over],np.r_[end,z+pinch+over],
                     np.r_[end,z+goal.height+pinch+.003],np.r_[end,z+max(pinch+over,goal.height+h+.020)]]
                if not apart(obs,hand,way):continue
                gap=reachable(geom,hand,way,[yaw]*6,tilt,az if tilt else 0.,both)
                if gap is not None:found=(tilt,float(np.linalg.norm(obs.arms[hand].xyz[:2]-at)),hand,way,az,yaw,gap);break
            if found:break
        if found:options.append(found)
    need(options,'no arm with verified route')
    tilt,_,hand,way,az,yaw,gap=min(options,key=lambda o:o[:3])
    return SimpleNamespace(kind='bottle',src=src,goal=goal,hand=hand,way=way,yaw=yaw,turn=0.,tilt=tilt,az=az,margin=gap,lane=top)

def run_place(obs,servo,recipe,detail,visual,helpers):
    import surface559 as surf
    refusal=None;rank=candidates(obs,obs.instruction,shape=(.08,.08))
    try:info,src,_=surf.select(obs,recipe,visual.source,visual.destination,helpers)
    except PlanningError as ex:
        refusal=str(ex);need(rank,refusal)
        # The pad is a thin separate layer; a box or book the model names is not.
        goal=rank[0];rows=upright(obs,visual.source,goal.xy);need(rows,refusal)
        bottles=[p for s,p in rows[:3]if s>rows[0][0]-1.2]
    else:
        bottles=[src]
        detail.update(info);at=np.asarray(info['goal'])
        goal=next((p for p in rank if np.linalg.norm(p.xy-at)<.012),None)
        if goal is None:goal=SimpleNamespace(xy=at,height=float(info['height']),size=np.array([.08,.08]))
    for src in bottles:
        try:
            need(min(goal.size)>.8*float(min(src.size)),'undersized support')
            plan=bottle_plan(obs,src,goal,recipe.arms);break
        except PlanningError:
            if src is bottles[-1]:raise
    detail['patch5']=dict(route='place',refused_first=refusal,tilt=plan.tilt,az=plan.az,yaw=plan.yaw,lane_m=plan.lane,margin=plan.margin,
        candidates=[describe(p)for p in rank[:4]])
    detail.update(source=src.xy.tolist(),goal=np.asarray(goal.xy).tolist(),height=float(goal.height),arm=plan.hand,waypoints=[p.tolist()for p in plan.way])
    carry(servo,plan,detail)
    return dict(source=src.xy.tolist(),goal=np.asarray(goal.xy).tolist(),arm=plan.hand)

# --------------------------------------------------------------------------------------------- installation
WHOLE=(0,0,1000,1000)
def soft_ground(ground):
    """A box that leaves the image is cut at its edge; without any box the geometry decides alone. No second model call."""
    def grounded(planner,obs,query,trace):
        plan=ground(planner,obs,query,trace)
        if plan is not None and plan.source is not None and plan.destination is not None:return plan
        H,W=obs.camera.rgb.shape[:2];size=448;scale=size/max(H,W);w,h=[max(28,round(x*scale/28)*28)for x in(W,H)]
        boxes=[]
        for hit in re.findall(r'\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]',trace.text or''):
            a,b,c,d=(min(1000,round(1000*int(v)/n))for v,n in zip(hit,(w,h,w,h)))
            boxes.append((a,b,c,d)if c-a>4 and d-b>4 else WHOLE)
        return SimpleNamespace(action='pick',source=boxes[0]if boxes else WHOLE,destination=boxes[1]if len(boxes)>1 else WHOLE)
    return grounded

PURPOSE=re.compile(r'\bfor (?:holding |storing )?(?:pills?|liquids?|medicine|tablets?|capsules?)(?:(?: or | and |, )(?:pills?|liquids?|medicine|tablets?|capsules?))*\b',re.I)
_done=False
def install():
    """Patch the base once. Import order: after compose559 can be imported, before the first rollout."""
    global _done
    if _done:return
    import compose559 as comp,surface559 as surf
    from scripts import twin_eval as twin
    from unittest.mock import patch
    parse,execute,sequence=surf.parse,comp.execute,comp.sequence
    def parse5(text,recipe,control):
        out=parse(text,recipe,control)
        if out is not None:return out
        short=' '.join(PURPOSE.sub(' ',text).split())
        if short==' '.join(text.split())or not re.search(r'\bpad\b',text,re.I):return None
        out=parse(short,recipe,control)
        return out if out is not None and out.op=='place'else None
    def execute5(frame,servo,recipe,detail,index,visual,previous):
        if recipe.op=='place'and recipe.items==('bottle',)and recipe.target=='pad':return run_place(frame,servo,recipe,detail,visual,comp)
        if recipe.op!='marked':return execute(frame,servo,recipe,detail,index,visual,previous)
        try:
            need(known(visual.source),'no model grounding')
            return execute(frame,servo,recipe,detail,index,visual,previous)
        except PlanningError as ex:
            if servo.log or servo.done:raise              # the base has moved: its own handling applies
            return run_marked(frame,servo,detail,visual,str(ex))
    def sequence5(env,obs,planner,mode,max_plans,save_frame,recipe):
        if not(recipe.op=='marked'or recipe.op=='place'and recipe.target=='pad'):return sequence(env,obs,planner,mode,max_plans,save_frame,recipe)
        with patch.object(twin,'ground',soft_ground(twin.ground)):return sequence(env,obs,planner,mode,max_plans,save_frame,recipe)
    surf.parse,comp.execute,comp.sequence=parse5,execute5,sequence5
    _done=True
