"""Panda forward and differential kinematics in the RoboCasa mobile base frame.
Constants are the published robot model. No simulator state is read. Joint angles are estimated
from the measured hand pose and the documented start posture."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
LO=np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-.0175,-2.8973])
HI=np.array([2.8973,1.7628,2.8973,-.0698,2.8973,3.7525,2.8973])
START=np.array([-.01612923,-1.03446714,-.02397936,-2.27550888,.03932365,1.51639493,.69615947])
DH=((0,.333,0),(0,0,-np.pi/2),(0,.316,np.pi/2),(.0825,0,np.pi/2),(-.0825,.384,-np.pi/2),(0,0,np.pi/2),(.088,0,np.pi/2))
TOOL=.1065+.097          # link7 origin to grip site along the tool axis
MOUNT=np.zeros(3)
_AL=[(a,d,np.cos(al),np.sin(al))for a,d,al in DH]
def chain(q,mount=None):
    """Origins of joint frames 1..7, the grip site and its rotation (y=pad travel is checked against tool.json, z=approach)."""
    T=np.eye(4);T[:3,3]=MOUNT if mount is None else mount;out=[T[:3,3].copy()];Z=[]
    for (a,d,ca,sa),t in zip(_AL,q):
        ct,st=np.cos(t),np.sin(t)
        T=T@np.array([[ct,-st,0,a],[st*ca,ct*ca,-sa,-d*sa],[st*sa,ct*sa,ca,d*ca],[0,0,0,1.]])
        out.append(T[:3,3].copy());Z.append(T[:3,2].copy())
    R=T[:3,:3]
    p=T[:3,3]+R[:,2]*TOOL
    c=np.sqrt(.5);H=R@np.array([[c,c,0],[-c,c,0],[0,0,1.]])@np.array([[0,1.,0],[-1.,0,0],[0,0,1.]])
    return p,H,np.array(out),np.array(Z)
def jac(q):
    p,H,o,Z=chain(q);J=np.zeros((6,7))
    d=p-o[1:8];a,b,c=Z.T;x,y,z=d.T
    J[0]=b*z-c*y;J[1]=c*x-a*z;J[2]=a*y-b*x;J[3:]=Z.T
    return p,H,o,J
WORK=[0]                 # iterations done so far: planning effort in steps, never in seconds
def rotvec(M):
    """Rotation vector of one matrix. The near half-turn case goes to scipy."""
    x,y,z=M[2,1]-M[1,2],M[0,2]-M[2,0],M[1,0]-M[0,1];s=np.sqrt(x*x+y*y+z*z)/2;c=(M[0,0]+M[1,1]+M[2,2]-1)/2
    if c<-.99:return Rot.from_matrix(M).as_rotvec()
    k=.5 if s<1e-8 else np.arctan2(s,c)/(2*s);return np.array([k*x,k*y,k*z])
def solve(q,p,H,n=40,tol=.002,pull=.05):
    """Damped steps from q with a weak pull to the start posture, like the controller's own null-space term."""
    q=q.copy()
    for _ in range(n):
        WORK[0]+=1;a,A,o,J=jac(q);e=np.r_[p-a,.35*rotvec(H@A.T)]
        if np.linalg.norm(e[:3])<tol and np.linalg.norm(e[3:])<.01:break
        s=min(1.,.10/max(1e-9,np.linalg.norm(e)));W=J.copy();W[3:]*=.35
        inv=W.T@np.linalg.inv(W@W.T+2e-4*np.eye(6))
        q=q+inv@(e*s)+(np.eye(7)-inv@W)@(pull*(START-q))
        q=np.clip(q,LO,HI)
    # Then the free direction, as the controller's posture term moves it: a share of the way in a step of a path, all the way for a pose that is held.
    if n>=60:q=rest(q)[0]
    elif n>=15:q=ease(q,p,H)
    a,A,o,J=jac(q)
    return q,float(np.linalg.norm(p-a)),float(np.linalg.norm(rotvec(H@A.T))),float(np.minimum(q-LO,HI-q).min())
def solve_many(q,P,H,n=80,tol=.002,pull=.05):
    """solve() for many goals at once from one start. Same steps, so the same answers."""
    m=len(P);Q=np.repeat(q[None],m,0);live=np.arange(m)
    def state(Q):
        k=len(Q);T=np.zeros((k,4,4));T[:]=np.eye(4);T[:,:3,3]=MOUNT;O=[];Z=[]
        for (a,d,ca,sa),t in zip(_AL,Q.T):
            ct,st=np.cos(t),np.sin(t);A=np.zeros((k,4,4));A[:,0,0]=ct;A[:,0,1]=-st;A[:,0,3]=a
            A[:,1,0]=st*ca;A[:,1,1]=ct*ca;A[:,1,2]=-sa;A[:,1,3]=-d*sa;A[:,2,0]=st*sa;A[:,2,1]=ct*sa;A[:,2,2]=ca;A[:,2,3]=d*ca;A[:,3,3]=1.
            T=T@A;O.append(T[:,:3,3]);Z.append(T[:,:3,2])
        R=T[:,:3,:3];p=T[:,:3,3]+R[:,:,2]*TOOL;c=np.sqrt(.5);C=np.array([[c,c,0],[-c,c,0],[0,0,1.]])@np.array([[0,1.,0],[-1.,0,0],[0,0,1.]])
        O=np.stack(O,1);Z=np.stack(Z,1);J=np.zeros((k,6,7));J[:,:3]=np.cross(Z,p[:,None]-O).transpose(0,2,1);J[:,3:]=Z.transpose(0,2,1);return p,R@C,J
    for it in range(n+1):
        if not len(live):break
        p,A,J=state(Q[live]);w=Rot.from_matrix(H[live]@A.transpose(0,2,1)).as_rotvec();d=P[live]-p
        if it==n:break
        go=~((np.linalg.norm(d,axis=1)<tol)&(.35*np.linalg.norm(w,axis=1)<.01));live=live[go]
        if not len(live):continue
        WORK[0]+=1+len(live)//16;J=J[go];e=np.c_[d[go],.35*w[go]];s=np.minimum(1.,.10/np.maximum(1e-9,np.linalg.norm(e,axis=1)));J[:,3:]*=.35
        Jt=J.transpose(0,2,1);inv=Jt@np.linalg.inv(J@Jt+2e-4*np.eye(6));x=Q[live]
        Q[live]=np.clip(x+(inv@(e*s[:,None])[...,None])[...,0]+((np.eye(7)-inv@J)@(pull*(START-x))[...,None])[...,0],LO,HI)
    p,A,J=state(Q);w=Rot.from_matrix(H@A.transpose(0,2,1)).as_rotvec()
    return Q,np.linalg.norm(P-p,axis=1),np.linalg.norm(w,axis=1),np.minimum(Q-LO,HI-Q).min(1)
def capsules(q):
    """Conservative link segments (a,b,radius) in the arm frame, distal links last."""
    p,H,o,_=chain(q);z=H[:,2]
    elbow=o[4];f=o[7]+z*.1065
    return [(o[1],o[3],.085),(o[3],o[4],.085),(elbow,o[5],.070),(o[5],o[7],.066),(o[7],f-z*.01,.055)]
def distance(x,a,b):
    d=b-a;y=x-a;t=np.clip((y@d)/max(1e-9,d@d),0,1);y=y-t[:,None]*d;return np.sqrt((y*y).sum(1))
def hand_parts(opening_m):
    """Axis-aligned bounds in the hand frame: x pad travel, y pad width, z approach. From tool.json."""
    h=opening_m/2
    return [(np.array([-.1045,-.0322,-.1235]),np.array([.1045,.0322,-.0310])),
            (np.array([h-.0005,-.0106,-.0445]),np.array([h+.0275,.0106,.0093])),
            (np.array([-h-.0275,-.0106,-.0445]),np.array([-h+.0005,.0106,.0093]))]
# Inertia of the published robot model: motor inertia per joint, then per link mass, centre in its frame, and moment (the model uses round links)
MOTOR=np.array([5.,2.5,5/3,1.25,1.,5/6,5/7])
_LINK=[(3.,(0,0,-.07),.3),(3.,(0,-.1,0),.3),(2.,(.04,0,-.05),.2),(2.,(-.04,.05,0),.2),(2.,(0,0,-.15),.2),(1.5,(.06,0,0),.1),(.5,(0,0,.08),.05),(.5,(0,0,.1065),.05),(.3,(0,0,.2765),.075),(.22,(0,0,.21),.025)]
def mass(q):
    """Inertia matrix of the arm in posture q."""
    T=np.eye(4);F=[]
    for (a,d,ca,sa),t in zip(_AL,q):
        ct,st=np.cos(t),np.sin(t);T=T@np.array([[ct,-st,0,a],[st*ca,ct*ca,-sa,-d*sa],[st*sa,ct*sa,ca,d*ca],[0,0,0,1.]]);F.append(T.copy())
    Z=np.array([f[:3,2]for f in F]);O=np.array([f[:3,3]for f in F]);M=np.diag(MOTOR).copy()
    for i,(m,c,I)in enumerate(_LINK):
        l=min(i,6);p=F[l][:3,:3]@np.array(c)+F[l][:3,3];Jv=np.cross(Z[:l+1],p-O[:l+1]);Jw=Z[:l+1];M[:l+1,:l+1]+=m*Jv@Jv.T+I*Jw@Jw.T
    return M
def swing(q):
    """The one joint direction that leaves the hand where it is, and how far along it the controller's posture term (towards START) wants to go."""
    J=jac(q)[3];z=np.linalg.svd(J)[2][6];M=mass(q);w=z@M;return z,float(w@(START-q)/(w@z))
def track(q,v,p,H,dt=.05,sub=2):
    """Joint estimate one control step later: the measured hand pose, and in the free direction the controller's own critically damped pull (gain 10).
    v is the joint speed in that direction."""
    for _ in range(sub):
        z,s=swing(q);u=float(z@v);u+=dt/sub*(10.*s-2*np.sqrt(10.)*u);v=z*u;q=np.clip(q+v*dt/sub,LO,HI)
        for _ in range(3):
            a,A,o,J=jac(q);e=np.r_[p-a,rotvec(H@A.T)]
            if np.linalg.norm(e)<1e-4:break
            iM=np.linalg.inv(mass(q));q=np.clip(q+iM@J.T@np.linalg.solve(J@iM@J.T+1e-6*np.eye(6),e),LO,HI)
    return q,v
def ease(q,p,H,share=.35):
    z,s=swing(q);q=np.clip(q+z*np.clip(share*s,-.12,.12),LO,HI);a,A,o,J=jac(q);e=np.r_[p-a,rotvec(H@A.T)];return q+J.T@np.linalg.solve(J@J.T+1e-5*np.eye(6),e)
def rest(q,n=40):
    """Where the arm ends up in the free direction with the hand held still. Returns the joints and the least room to a stop."""
    p,H=chain(q)[:2]
    for _ in range(n):
        z,s=swing(q)
        if abs(s)<.01:break
        q=np.clip(q+z*np.clip(.5*s,-.15,.15),LO,HI)
        for _ in range(3):
            a,A,o,J=jac(q);e=np.r_[p-a,rotvec(H@A.T)];q=q+J.T@np.linalg.solve(J@J.T+1e-5*np.eye(6),e)
    return q,float(np.minimum(q-LO,HI-q).min())
def coupling(q):
    """How the hand really accelerates per wanted push (x,y,z,turns). The robot's own controller treats place and direction as if they did not
    influence each other; this is the 6x6 matrix that says how much they do in posture q (identity: no influence)."""
    M=mass(q)
    J=jac(q)[3];W=J@np.linalg.solve(M,J.T);D=np.zeros((6,6));D[:3,:3]=np.linalg.inv(W[:3,:3]);D[3:,3:]=np.linalg.inv(W[3:,3:]);return W@D
