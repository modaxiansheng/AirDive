"""Estimate the visible faucet outlet relative to its shaft, then sweep the outlet."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from depth import cloud,hand,rotation
import roll
norm=np.linalg.norm
def estimate(frame,r):
    original=straight(frame,r)
    if original is not None or r.get('foreign_pixels',0)>5:return original
    return tall_tip(frame,r)
def straight(frame,r):
    x0,y0=r['pairs'][0]['stem'];t=r['surface']
    p=cloud(frame).reshape(-1,3)
    if not np.isfinite(p).all():return
    x,y,z=(p-[x0,y0,t]).T
    visible=(abs(y)<.045)&(x<-.145)&(x>-.31)&(z>.124)&(z<.46)
    r['tip_pixels']=int(visible.sum())
    if visible.sum()<43:return
    radius=np.quantile(-x[visible],.92)
    end=visible&(-x>radius-.014)
    if end.sum()<18 or np.ptp(y[end])>.043 or not .171<radius<.285:return
    yhat=np.median(y[end])
    pos=np.r_[x0-np.median(-x[end]),y0+yhat,t+np.quantile(z[end],.48)]
    r['tip']=pos
    if not (.353<pos[0]<.624 and abs(yhat)<.016 and abs(pos[1])<.228 and 1.035<pos[2]<1.332):return
    rho=x0-pos[0]
    r['tip_radius']=rho
    # Require an unobscured strip around the expected arc, excluding the visible
    # fixed areas of the pipe and the current faucet tip.
    rel=p-np.r_[x0,y0,pos[2]]
    around=(np.abs(norm(rel[:,:2],axis=1)-rho)<.056)&(rel[:,0]<-.091)&(np.abs(rel[:,2])<.036)
    other=around&(abs(y)>.046)
    r['foreign_pixels']=int(other.sum())
    if other.sum()>5:return
    return np.r_[x0,y0,pos[2],rho]
class Stop(Exception):pass
def guide(f,tip,s,step,grab,r,limit):
    a,b,h,radius=tip
    log=r['rinse']=[]
    remaining=limit
    M=roll.pose(np.r_[1.,0.,0.],1.17,0.)
    pose=R.from_matrix(M)
    alt=R.from_matrix(roll.pose(np.r_[1.,0.,0.],1.17,np.pi))
    initial=R.from_quat(s['rot'])*R.from_euler('z',-np.pi/2)
    if (alt*initial.inv()).magnitude()<(pose*initial.inv()).magnitude():pose=alt
    center=np.r_[a,b,h]
    def move(phase,goal,n,tol,cap):
        nonlocal s,remaining
        item=dict(phase=phase,goal=goal)
        log.append(item)
        if not(.222<goal[0]<.687 and abs(goal[1])<.414 and 1.02<goal[2]<1.376):raise Stop('outside reach '+phase)
        residual=[]
        for j in range(n+1):
            wrist=hand(s)
            err=goal-wrist;distance=norm(err)
            rv=(pose*(R.from_quat(s['rot'])*R.from_euler('z',-np.pi/2)).inv()).as_rotvec()
            ang=norm(rv)
            item.update(got=wrist,d=distance,n=j,ang=ang)
            if not(.18<wrist[0]<.795 and abs(wrist[1])<.425 and .987<wrist[2]<1.414):raise Stop('motion envelope')
            if norm(s['base']-f['base'])>.031 or norm(rotation(f['quat'])-rotation(s['quat']))>.045:raise Stop('base movement')
            if s['opening']*.08>.005:raise Stop('finger clearance')
            if distance<tol and ang<.103:return
            # On a return arc the wrist can pass the lateral waypoint
            # while compliant contact leaves a small vertical error.
            # Do not drive it back into the spout to remove that overshoot.
            if (phase=='sweep right' and j==n and distance<.013 and
                0.<err[1]<.009 and abs(err[0])<.005 and abs(err[2])<.011
                and ang<.035 and s['opening']*.08<.0018):
                item['crossed']=True
                return
            if j==n or remaining<2:raise Stop('short '+phase)
            residual.append(distance+.08*ang)
            if len(residual)>15 and min(residual[-6:])>min(residual[-14:-6])-.001:raise Stop('blocked '+phase)
            cmd={'action.end_effector_position':err/max(.045,distance/cap),'action.end_effector_rotation':rv/max(.42,ang/.34),
                 'action.gripper_close':np.ones(1),'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)}
            done,s=step(cmd,phase);remaining-=1
            if done:raise Stop('native end')
    def arc(theta,rho=radius):
        return center+rho*np.r_[-np.cos(theta),np.sin(theta),0.]
    try:
        # The hand is still on the right of the pipe after opening. Withdraw
        # horizontally before changing height; never cross through the stem.
        home=hand(s)
        move('clear lever',np.r_[a-radius-.084,home[1],home[2]],67,.018,.64)
        move('face outlet',arc(-.34,radius+.093),55,.017,.57)
        move('approach',arc(-.29),42,.010,.43)
        for theta in np.linspace(-.19,.574,9):
            move('sweep left',arc(theta),18,.008,.29)
        move('away',arc(.378,radius+.105),43,.015,.51)
        w=grab('turned')
        pc=cloud(w).reshape(-1,3)-center
        rho=norm(pc[:,:2],axis=1)
        theta=np.arctan2(pc[:,1],-pc[:,0])
        visible=(abs(pc[:,2])<.056)&(abs(rho-radius)<.032)&(theta>.31)&(theta<1.35)
        r['turned_count']=int(visible.sum())
        if visible.sum()<14:raise Stop('no turned evidence')
        angle=float(np.median(theta[visible]))
        r['orientation']=angle
        if np.percentile(abs(theta[visible]-angle),90)>.138 or not .45<angle<1.06:raise Stop('uncertain orientation')
        pull=angle+.22
        for beta in np.linspace(.378,pull,5)[1:]:
            move('pass around',arc(beta,radius+.081),27,.015,.46)
        # The outlet swings toward the palm on the return stroke. Check the
        # entire radial entry against the last observation. A blocked palm
        # can be aligned with the outlet while the fingers are still clear.
        H,F=roll.tool()
        shell=pc+center
        outside=arc(pull,radius+.081)
        def margin(origin,goal,orient):
            return min(roll.separation(shell,np.vstack([V@orient.as_matrix().T+pt
                           for pt in (origin,goal)]))for V in (H,F))
        initial_gap=margin(hand(s),arc(pull),pose)
        r['entry_gap']=initial_gap
        radial=initial_gap<.003
        neutral=pose
        if radial:
            if margin(hand(s),outside,pose)<.006:raise Stop('no turning space')
            move('center turn',outside,22,.005,.23)
            origin=hand(s)
            yaw=min(angle+.06,.85)
            turn=lambda phi:R.from_rotvec([0.,0.,-phi])*neutral
            # At most 0.16 m from the rotation centre, angular sampling
            # contributes less than 2.2 mm to the clearance uncertainty.
            gap=min(margin(origin,origin,turn(t))for t in np.linspace(0.,yaw,33))
            entry=margin(origin,arc(pull),turn(yaw))
            r['turn_clearance']=[gap,entry]
            # A high spout can foul the palm, whereas a long drop gives
            # clearance for a smaller horizontal approach. Never infer
            # this from the tap type. Check the swept volumes in the view.
            flat=lambda beta:R.from_rotvec([0.,-beta,0.])*neutral
            reach=flat(.39)
            cg=min(margin(origin,origin,flat(t))for t in np.linspace(0.,.39,17))
            eg=margin(origin,arc(pull),reach)
            pg=roll.separation(shell,np.vstack([H@reach.as_matrix().T+pt
                                 for pt in (arc(pull),arc(angle+.04))]))
            r['flat_clearance']=[cg,eg,pg]
            if min(cg,eg,pg)>=.008:
                # A hand can hide the underside of the outlet. Rotate
                # the previously exposed shape with the observed bend,
                # and sweep the uncertainty in its estimated angle too.
                first=cloud(f).reshape(-1,3)-center
                near=(abs(first[:,1])<.04)&(abs(first[:,0]+radius)<.041)&(abs(first[:,2])<.115)
                if near.sum()<42:raise Stop('limited original surface')
                shell=np.vstack([shell]+[R.from_rotvec([0.,0.,-alpha]).apply(first[near])+center
                             for alpha in np.linspace(angle-.035,angle+.035,5)])
                pull+=.025
                # Turn the narrow side of the palm towards the spout.
                # This lowers the required horizontal yaw during the turn.
                actual=R.from_quat(s['rot'])*R.from_euler('z',-np.pi/2)
                wrist_spin=R.from_rotvec([0.,0.,-np.pi/2])
                turn=lambda phi:R.from_rotvec([0.,0.,-phi])*flat(.28)*wrist_spin
                yaw=.24
                new=turn(yaw)
                sweep=(new*actual.inv()).as_rotvec()
                if norm(sweep)>1.78:raise Stop('excessive hand rotation')
                rotations=[R.from_rotvec(t*sweep)*actual for t in np.linspace(0.,1.,65)]
                radius_bound=max(norm(p,axis=1).max()for p in (H,F))
                reserve=radius_bound*norm(sweep)/128
                gaps=[margin(origin,origin,m) for m in rotations]
                seg=margin(origin,arc(pull),new)
                palm=roll.separation(shell,np.vstack([H@new.as_matrix().T+pt
                                      for pt in (arc(pull),arc(angle+.04))]))
                r['combined_clearance']=[min(gaps)-reserve,seg,palm]
                if min(r['combined_clearance'])<.008:raise Stop('combined arc obstructed')
                for pose in rotations[16:64:16]:
                    move('side alignment',origin,35,.009,.23)
                pose=new
            else:
                if gap<.005 or entry<.005:raise Stop('obstruction on return')
                pose=turn(yaw)
            move('face shaft',origin,32,.009,.23)
        move('opposite',arc(pull),40,.011,.38)
        for theta in np.linspace(pull-.09,-.59,17):
            # A vertical finger pair can keep moving sideways without
            # pitching the wrist across its neutral azimuth under load.
            if radial:
                lower=0. if 'combined_clearance' in r else -.33
                pose=turn(np.clip(theta,lower,yaw))
            move('sweep right',arc(theta),18,.009,.29)
        raise Stop('no native completion')
    except Stop as stop:
        return str(stop)

def tall_tip(frame,r):
    """Measure the free end of a tall arch. Reject discontinuous pipes or occlusion."""
    a,b=r['pairs'][0]['stem']
    surface=r['surface']
    samples=cloud(frame).reshape(-1,3)
    if not np.isfinite(samples).all():return
    local=samples-np.r_[a,b,surface]
    x,y,z=local.T
    if 'reference' in r:
        # Register a high arch to the measured outlet, compensating
        # for the small yaw change while applying the faucet lever.
        rho=norm(local[:,:2],axis=1);theta=np.arctan2(y,-x)
        near=(rho>.26)&(rho<.349)&(abs(theta)<.21)&(z>.165)&(z<.345)
        high=(rho>.10)&(rho<.26)&(abs(theta)<.21)&(z>.365)&(z<.495)
        if near.sum()<60 or high.sum()<42:return
        angle=np.median(theta[near])
        if abs(angle)>.146 or abs(np.median(theta[high])-angle)>.05:return
        if np.quantile(abs(theta[near]-angle),.95)>.076:return
        x,y,z=R.from_rotvec([0.,0.,angle]).apply(local).T
        r['observed_orientation']=angle
    pipe=(x<-.26)&(x>-.349)&(abs(y)<.044)&(z>.128)&(z<.38)
    if pipe.sum()<72:return
    low=np.quantile(z[pipe],.02)
    if not .18<low<.25:return
    rows=[]
    for dz in np.arange(0.,.100,.025):
        j=pipe&(z>=low+dz)&(z<low+dz+.025)
        if j.sum()<9 or np.ptp(x[j])>.031 or np.ptp(y[j])>.038:return
        rows.append((np.median(-x[j]),np.median(y[j]),np.ptp(z[j])))
    if np.min(np.array(rows)[:,2])<.014:return
    d,v,_=np.median(rows,axis=0)
    if not .286<d<.332 or abs(v)>.017 or np.ptp(np.array(rows)[:,0])>.016:return
    bridge=(x>-.25)&(x<-.06)&(abs(y)<.031)&(z>.34)&(z<.49)
    if bridge.sum()<35 or np.ptp(x[bridge])<.152:return
    h=surface+low+.045
    if not (1.144<h<1.251 and .371<a-d<.51 and abs(b)<.14):return
    rel=samples-np.r_[a,b,h]
    around=(abs(norm(rel[:,:2],axis=1)-d)<.056)&(x<-.091)&(abs(rel[:,2])<.036)
    other=around&(abs(y)>.046)
    tip=np.r_[a,b,h]+R.from_rotvec([0.,0.,-r.get('observed_orientation',0.)]).apply([-d,v,0.])
    if 'reference' in r and norm(r['reference']-tip)>.022:return
    r.update(tower_rows=rows,arch_points=int(bridge.sum()),tip=tip,tip_radius=d,foreign_pixels=int(other.sum()))
    if other.sum()>5:return
    return np.r_[a,b,h,d]
