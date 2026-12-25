"""Stove dial recognition in calibrated primary observations only."""
import numpy as np,re
from scipy.spatial.transform import Rotation as R
from depth import cloud,hand,rotation
from numpy.linalg import norm
class Stop(Exception):pass
def yes(ok,reason):
    if not ok:raise Stop(reason)
def pose(d):return (R.from_quat(d['rot'])*R.from_euler('z',-np.pi/2)).as_matrix()
def orientation(theta):
    s,c=np.sin(theta),np.cos(theta)
    return np.array([[0.,0.,1.],[s,c,0.],[-c,s,0.]])
def axis(q):
    vals,vec=np.linalg.eigh(np.cov(q[:,1:].T))
    a=(np.arctan2(*vec[:,1][::-1])+np.pi/2)%np.pi-np.pi/2
    return a,np.sqrt(vals[1]/max(1e-9,vals[0]))
def detect(text,f,log):
    command=re.fullmatch(r'turn off the (front|back) (left|right) burner of the stove',text.strip(' .').lower())
    yes(command,'unmatched')
    side=1 if command[2]=='left' else -1
    yes(f['rgb'].shape==(256,256,3)and f['depth'].shape==(256,256),'camera size')
    pts=cloud(f).reshape(-1,3)
    yes(np.isfinite(pts).all(),'bad points')
    x,y,z=pts.T
    r,g,b=f['rgb'].astype(float).reshape(-1,3).T
    region=(x>.060)&(x<.89)&(abs(y)<.53)&(z>.885)&(z<.990)
    flame=region&(b>70)&(b>1.4*r)&(b>1.35*g)
    log.update(blue=int(flame.sum()))
    yes(25<=flame.sum()<780,'no isolated flame')
    fire=np.median(pts[flame],axis=0);log['fire']=fire
    yes(.033<fire[1]*side<.36 and max(np.ptp(pts[flame],axis=0))<.26,'flame side or spread')
    ctr=(x>.06)&(x<fire[0]-.093)&(abs(y)<.43)&(z>.813)&(z<.872)
    counts,edges=np.histogram(x[ctr],bins=np.arange(.06,.71,.002))
    peak=edges[counts.argmax()]+.001
    walls=ctr&(abs(x-peak)<.003)
    log.update(panel=int(walls.sum()))
    yes(walls.sum()>=90 and np.ptp(y[walls])>.16,'vertical support')
    face=float(np.median(x[walls]))
    yes(.13<fire[0]-face<.64,'fire outside panel')
    ridge=pts[ctr&(face-x>.021)&(face-x<.038)]
    yes(len(ridge)>=15,'insufficient relief')
    ridge=ridge[np.argsort(ridge[:,1])]
    bank=[]
    for q in np.split(ridge,np.flatnonzero(np.diff(ridge[:,1])>.018)+1):
        if len(q)<8:continue
        a,shape=axis(q);extent=np.ptp(q,axis=0)
        if not (.019<norm(extent[1:])<.067 and shape>1.82):continue
        c=(q.min(0)+q.max(0))*.5
        c[0]=np.quantile(q[:,0],.1)
        hull=pts[ctr&(abs(y-c[1])<.032)&(x<face-.005)&(x>face-.040)]
        if len(hull)<23 or not .027<np.ptp(hull[:,1])<.062:continue
        bank.append(dict(theta=a,n=len(q),axis_ratio=shape,location=c,body_points=len(hull)))
    log.update(face=face,bank=bank)
    upright=[u for u in bank if abs(u['theta'])>1.38]
    angled=[u for u in bank if abs(u['theta'])<1.13 and .065<side*u['location'][1]<.39]
    yes(len(upright)>=1 and len(angled)==1,'not unique')
    item=angled[0];cp=item['location'].copy();theta=item['theta']
    adjacent=[v for v in upright if side*v['location'][1]>.025 and
              .062<abs(v['location'][1]-cp[1])<.183 and abs(v['location'][2]-cp[2])<.011]
    yes(len(adjacent)==1,'missing same-side vertical neighbor')
    ref=adjacent[0]['location']
    yes((side*(cp[1]-ref[1])>0)==(command[1]=='front'),'inconsistent knob order')
    yes(abs(ref[0]-cp[0])<.005 and abs(cp[1]-fire[1])<.249,'depth or lateral mismatch')
    cp[2]=(cp[2]+ref[2])*.5
    target=cp+[.0026,0.,0.]
    log.update(target=target,angle_deg=np.rad2deg(theta))
    return target,theta,face
def sweep(f,t,theta,face,record):
    import roll
    from mesh import flange
    H,F=roll.tool()
    J=flange()
    pts=cloud(f).reshape(-1,3)
    h=hand(f);u=pose(f)
    yes(.18<h[0]<.32 and abs(h[1])<.08 and 1.20<h[2]<1.39 and u[2,2]<-.9,'home')
    # Only the pivot and observed stem may move. Preserve the surrounding fascia and rim.
    anchored=(norm(pts[:,1:]-t[1:],axis=1)<.0245)&(pts[:,0]<face-.010)&(pts[:,0]>face-.040)
    yes(anchored.sum()>=22,'missing pivot')
    scene=pts[~anchored]-t
    near=scene[(scene[:,0]>-.387)&(scene[:,0]<.031)&(abs(scene[:,1])<.235)&(abs(scene[:,2])<.218)]
    angles=np.linspace(theta,np.copysign(np.pi/2,theta),12)
    # Maximal closing and opening envelope at the target, plus the axial approach.
    gaps=[];V=[]
    for a in np.split(F,2):
        V.append(np.vstack([a+[np.sign(a[:,0].mean())*w,0.,0.] for w in (0.,.017)]))
    for a in angles:
        row=[]
        for part in [*V,H,J]:
            b=part@orientation(a).T
            row.append(roll.separation(near,np.vstack([b,b+[-.073,0.,0.]])))
        gaps.append(row)
    record.update(contact_mm=np.min(gaps,axis=0)*1000,rotated_deg=np.rad2deg(angles))
    yes(np.min(gaps)>.0025,'contact corridor')
    # The first motion is a base retreat, with the arm stationary above the cooktop.
    width=min(.65,max(.40,f['opening']))
    R=pose(f)
    for part in [H,*[a+[np.sign(a[:,0].mean())*.04*width,0.,0.]for a in np.split(F,2)]]:
        yes(np.min((part@R.T+h)[:,2])>1.14,'initial height')
    front=pts[(pts[:,0]>.02)&(pts[:,0]<h[0]+.13)&(abs(pts[:,1])<.17)&(pts[:,2]>1.112)&(pts[:,2]<1.195)]
    record['approach_obstacles']=len(front)
    yes(not len(front),'high obstacle')
    distance=.520-t[0]
    yes(.069<distance<.391 and norm(t[:2]+[distance,0])<.615,'stance')
    return distance
