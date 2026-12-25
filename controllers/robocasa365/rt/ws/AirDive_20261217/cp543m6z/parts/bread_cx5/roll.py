"""A contact frame from a visible central patch and an observed lateral ridge."""
import numpy as np, json
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from pathlib import Path
class Unverified(Exception):pass
def check(b,why):
    if not bool(b):raise Unverified(why)
def angle(x,y):return float(np.degrees(np.arccos(np.clip(x@y,-1.,1.))))
def pose(n,pitch,roll):
    yaw=np.arctan2(n[1],n[0]);c,s=np.cos(yaw),np.sin(yaw)
    return Rotation.from_rotvec(-pitch*np.array([-s,c,0.])).as_matrix()@np.array([[-s,c,0.],[c,s,0.],[0.,0.,-1.]])@Rotation.from_rotvec([0,0,roll]).as_matrix()
def tool():
    db=json.loads(Path(__file__).with_name('tool.json').read_text())
    x,y,z=np.array(db['hand']['vertices']).T;hand=np.c_[-y,x,z-.097]
    x,y,z=np.array(db['finger']['vertices']).T;f=np.c_[-y-.001,x,z-.0446]
    pad=np.array([[a,b,c] for a in (-.008,0) for b in (-.008,.008) for c in (-.0116,.0044)])
    f=np.vstack((f,pad))
    return hand,np.vstack([f,f*[-1,-1,1]])
def separation(points,vertices):
    """Lower bound via support planes, clipped at 20 mm by an expanded AABB."""
    tol=.02
    keep=np.all((points>=vertices.min(0)-tol)&(points<=vertices.max(0)+tol),axis=1)
    if not keep.any():return tol
    eq=ConvexHull(vertices).equations
    return float(min(tol,min(np.max(z@eq[:,:3].T+eq[:,3],axis=1).min()for z in np.array_split(points[keep],1+int(keep.sum())//1024))))
def sweep(pc,V,n,rotation):
    """Full translation after alignment, plus sampled prealignment with Lipschitz guard."""
    p=np.arccos(-n[2]);rot=pose(n,p,rotation)
    closing=np.array([-.072,.011])[:,None,None]*n
    Vmax=np.linalg.norm(V,axis=1).max()
    gaps=[]
    # Include both attainable axial signs, the entire push corridor and full withdrawal distance.
    for sign in [1,-1]:
        v=V*[sign,sign,1]
        fixed=np.vstack([v@rot.T+d*n for d in [-.115,.011]])
        g=separation(pc,fixed)
        # Rasterise prealignment and bound maximum travel between samples.
        count=16
        bound=(.083+Vmax*.4*p)/(2*count)
        for alpha in np.linspace(0,1,count+1):
            R=pose(n,p*(.6+.4*alpha),rotation)
            verts=v@R.T+(-.155+.083*alpha)*n
            g=min(g,separation(pc,verts)-bound)
        gaps.append(float(g*1000))
    return gaps
def inspect(frame,point,normal,report,angle_choice,extra_span=0.):
    # RGB-D and public tool dimensions only. No scene, labels, rollout or seed.
    n=np.asarray(normal,float);point=np.asarray(point,float)
    check(abs(np.linalg.norm(n)-1)<1e-6 and np.isfinite(point).all(),'input')
    z=frame.depth
    check(np.isfinite(z).all() and z.min()>0,'raw depth')
    v,u=np.indices(z.shape)
    R=frame.T[:3,:3]@np.linalg.inv(frame.K)
    q=(np.stack([u,v,np.ones_like(u)],-1)@R.T*z[...,None]+frame.T[:3,3]-point).reshape(-1,3)
    radii=np.linalg.norm(q,axis=1)
    # Beyond 0.37 m exceeds the entire nominal contact reach.
    pc=q[radii<.37]
    info=report.setdefault('local',[])
    normals=[]
    for mm in [16,22]:
        close=q[radii<=mm/1000]
        check(len(close)>=36,'insufficient central support')
        val,vec=np.linalg.eigh(np.cov(close.T))
        direction=vec[:,0]*np.sign(n@vec[:,0])
        residual=float(np.sqrt(max(0,val[0])))
        bias=float(abs(close.mean(0)@direction))
        info.append(dict(radius_mm=mm,support=len(close),residual_mm=1000*residual,bias_mm=1000*bias,n=direction.tolist()))
        check(residual<=.0007 and bias<=.001 and np.sqrt(val[1])>mm*.00035,'central patch not planar')
        normals.append(direction)
    a=normals[-1]
    ray=point-frame.T[:3,3]
    check(angle(*normals)<2 and abs(a[2])<.15 and a@ray>=.35*np.linalg.norm(ray),'ambiguous central normal')
    report['axis_delta_deg']=angle(n,a)
    check(report['axis_delta_deg']<=35,'inconsistent centre')
    if report['axis_delta_deg']<2:a=n
    x=np.cross([0,0,1],a);x/=np.linalg.norm(x);y=np.cross(a,x)
    coords=pc@np.stack([x,y,a],axis=1)
    dx,dy,dn=coords.T
    lip=(dn<-.010)&(dn>-.100)&(abs(dx)<.11+extra_span)&(abs(dy)<.04)
    check(int(lip.sum())>=32 and np.sum(dx[lip]>0)*np.sum(dx[lip]<0)==0,'no unique side ridge')
    check((dy[lip]<-.015).sum()>=8 and (dy[lip]>.015).sum()>=8,'ridge coverage')
    report.update(ridge_count=int(lip.sum()),ridge_range_mm=(np.stack([coords[lip].min(0),coords[lip].max(0)])*1000).tolist(),old_axis=n.tolist(),new_axis=a.tolist())
    hand,fingers=tool()
    report['old_palm_mm']=sweep(pc,hand,n,0.)
    report['new_palm_mm']=sweep(pc,hand,a,angle_choice)
    report['new_fingers_to_ridge_mm']=sweep(pc[dn<-.008],fingers,a,angle_choice)
    check(min(report['new_palm_mm']+report['new_fingers_to_ridge_mm'])>=8,'less than 8 mm clearance')
    return a
