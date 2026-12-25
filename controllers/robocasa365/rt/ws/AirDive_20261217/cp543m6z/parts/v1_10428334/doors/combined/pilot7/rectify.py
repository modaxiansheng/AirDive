"""Read symbols in the front plane using the native wrist pose and the left shoulder estimate."""
import numpy as np,cv2
from depth import rotation
def pixels(v,w,pt):
    p=pt@rotation(v['quat']).T+np.r_[v['base'][:2],0]
    q=(p-w['T'][:3,3])@w['T'][:3,:3]
    u=q@w['K'].T
    assert np.all(q[...,2]>.02)
    return u[...,:2]/u[...,2,None]
def read(v,w,p,halfwidth=.025,left=.025,right=.025,res=.001):
    along,vertical=np.meshgrid(np.arange(-halfwidth,halfwidth+res/2,res), np.arange(-left,right+res/2,res))
    xyz=p-np.stack([np.zeros_like(along),along,vertical],axis=-1)
    uv=pixels(v,w,xyz)
    return cv2.remap(w['rgb'],uv.astype(np.float32),None,cv2.INTER_LINEAR,borderValue=(0,0,0)),uv
def mono(x):
    return np.mean(x,axis=2).astype(int)
def text(a,top=125):
    s=' .-=+x#@'
    for l in a:
        print(''.join(s[min(len(s)-1,max(0,int((x-7)*len(s)/top)))]for x in l))
if __name__=='__main__':
 import json
 for i in [0,1]:
    w=np.load('ad543doorm5-wrists/t%d.wrist.npz'%i);v=np.load('ad543doorm3-panels/t%d.panel.npz'%i)
    result=json.load(open('ad543doorm5-trace/t%d.result.json'%i))['outcome']
    p=np.array([result['button'][0],np.mean([q['y']for q in result['centers']]),result['button'][2]])
    a,uv=read(v,w,p,.050,.017,.012,.00125)
    print(i,'MAX',int(a.max()))
    text(mono(a),100)

def bilinear(v,w,p,h,L,R,res):
    """Compute the expanded crop directly, with explicit subpixel weights."""
    along,vertical=np.meshgrid(np.arange(-h,h+res/2,res),np.arange(-L,R+res/2,res))
    xyz=p-np.stack([np.zeros_like(along),along,vertical],axis=-1)
    uv=pixels(v,w,xyz)
    x,y=uv.transpose(2,0,1)
    if not np.isfinite(uv).all():return np.zeros_like(x,dtype=np.uint8)[...,None].repeat(3,axis=2),uv
    a=np.floor(x).astype(int);b=np.floor(y).astype(int)
    x=(x-a)[...,None];y=(y-b)[...,None]
    padded=np.pad(w['rgb'].astype(float),((1,1),(1,1),(0,0)))
    def sample(yy,xx):
        return padded[np.clip(yy+1,0,len(padded)-1),np.clip(xx+1,0,len(padded[0])-1)]
    u=(1-y)*((1-x)*sample(b,a)+x*sample(b,a+1))+y*((1-x)*sample(b+1,a)+x*sample(b+1,a+1))
    return np.floor(u+.5).astype('uint8'),uv
