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
def solve(q,p,H,n=40,tol=.002,pull=.05):
    """Damped steps from q with a weak pull to the start posture, like the controller's own null-space term."""
    q=q.copy()
    for _ in range(n):
        a,A,o,J=jac(q);e=np.r_[p-a,.35*Rot.from_matrix(H@A.T).as_rotvec()]
        if np.linalg.norm(e[:3])<tol and np.linalg.norm(e[3:])<.01:break
        s=min(1.,.10/max(1e-9,np.linalg.norm(e)));W=J.copy();W[3:]*=.35
        inv=W.T@np.linalg.inv(W@W.T+2e-4*np.eye(6))
        q=q+inv@(e*s)+(np.eye(7)-inv@W)@(pull*(START-q))
        q=np.clip(q,LO,HI)
    a,A,o,J=jac(q)
    return q,float(np.linalg.norm(p-a)),float(np.linalg.norm(Rot.from_matrix(H@A.T).as_rotvec())),float(np.minimum(q-LO,HI-q).min())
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
