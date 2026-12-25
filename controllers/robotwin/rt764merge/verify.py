"""Pure kinematic diagnostic against a static ALOHA arm, no cuRobo or physical controller."""
from pathlib import Path
import os,json,yaml,sys,numpy as np,xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
root=Path(__file__).resolve().parents[1]

import arm
base=Path(os.environ['RTROOT'])/'assets/embodiments/aloha-agilex'
starts=np.vstack((np.zeros(6),np.random.default_rng(595).uniform(-np.pi,np.pi,(11,6))))

class Kinematics:
    def __init__(self,name):
        prefix='fl'if name=='left'else'fr'
        self.seq=arm.chain(base,prefix)
        self.home=arm.parameters(self.seq).home
        cfg=yaml.safe_load((base/f'curobo_{name}.yml').read_bytes())['robot_cfg']['kinematics']
        self.buffer=cfg['collision_sphere_buffer'];assert self.buffer==.004
        links=cfg['collision_link_names']
        cloud=yaml.safe_load((base/f'collision_aloha_{name}.yml').read_bytes())['collision_spheres']
        xml=ET.parse(base/'urdf/arx5_description_isaac.urdf')
        ignore=cfg['self_collision_ignore']
        self.spheres=[]
        for k in links:
            if k==prefix+'_base_link':idx=1
            elif k.endswith('_camera')or int(k[-1])>6:idx=7
            else:idx=int(k[-1])+1
            x=np.array([s['center']for s in cloud[k]])
            radii=[s['radius']for s in cloud[k]]
            if idx==7 and k!=prefix+'_link6':
                j=xml.find(f"joint/child[@link='{k}']/..")
                assert j.find('parent').get('link')==prefix+'_link6'
                o=j.find('origin')
                r=Rotation.from_euler('xyz',np.fromstring(o.get('rpy'),sep=' ')).as_matrix()
                if j.get('type')=='prismatic':
                    value=cfg['lock_joints'][j.get('name')]
                    x=x+np.fromstring(j.find('axis').get('xyz'),sep=' ')*value
                else:assert j.get('type')=='fixed'
                x=x@r.T+np.fromstring(o.get('xyz'),sep=' ')
            self.spheres.extend((k,idx,centre,r)for centre,r in zip(x,radii,strict=True)if r>0)
        self.indices=np.array([s[1]for s in self.spheres])
        self.centres=np.array([s[2]for s in self.spheres])
        self.radii=np.array([s[3]for s in self.spheres])
        self.pairs=np.array([(i,j)for i,(a,*_)in enumerate(self.spheres)for j,(b,*_)in enumerate(self.spheres)
                 if i<j and a!=b and a not in ignore.get(b,[]) and b not in ignore.get(a,[])]).T
        # Explicit check of the analytic position / orientation Jacobian.
        q=starts[1]
        v,jac=self.evaluate(q)
        diff=np.stack([(self.evaluate(q+d)[0]-self.evaluate(q-d)[0])/(2.e-6)for d in np.eye(6)*1e-6],axis=1)
        assert np.max(abs(jac-diff))<1e-7

    def evaluate(self,q):
        _,_,trace=arm.fk(self.seq,q)
        p,R=trace[-1]
        axes=np.array([r@v for (_,_,v),(_,r) in zip(self.seq[2:],trace[2:],strict=True)])
        pts=np.array([x for x,_ in trace[2:]])
        j1=np.cross(axes,p-pts)
        j2=np.cross(axes[:,None,:],R.T[None,:,:]).swapaxes(1,2).reshape(6,-1)
        return np.r_[p,R.ravel()*.10],np.c_[j1,j2*.10].T

    def margins(self,q):
        _,_,seq=arm.fk(self.seq,np.linspace(0,1,21)[:,None]*q)
        xyz=np.stack([p for p,_ in seq],axis=1)[:,self.indices]
        rot=np.stack([r for _,r in seq],axis=1)[:,self.indices]
        spheres=xyz+np.einsum('baij,aj->bai',rot,self.centres)
        i,j=self.pairs
        gap=np.linalg.norm(spheres[:,i]-spheres[:,j],axis=2)-(self.radii[i]+self.radii[j])
        endpoint=float(gap[-1].min())
        worst=int(gap[-1].argmin())
        link_pair=[self.spheres[ix][0]for ix in self.pairs[:,worst]]
        assert np.isfinite(gap).all()
        return dict(anchor=float(gap[0].min()),end=endpoint,linear=float(gap.min()),pair=link_pair)

    def solve(self,v):
        p=v[:3];R=Rotation.from_quat(np.roll(v[3:7],-1))
        goal=np.r_[p,R.as_matrix().ravel()*.10]
        prev=None
        def fk(q):
            nonlocal prev
            if prev is None or not np.array_equal(prev[0],q):prev=(q.copy(),*self.evaluate(q))
            return prev[1:]
        results=[]
        for idx,start in enumerate(starts):
            solved=least_squares(lambda q:fk(q)[0]-goal,start,jac=lambda q:fk(q)[1],bounds=(-10.,10.),max_nfev=60)
            angles=(solved.x+np.pi)%(2*np.pi)-np.pi
            _,_,seq=arm.fk(self.seq,angles)
            pt,rot=seq[-1]
            shift=float(np.linalg.norm(pt-p));angle=float((R.inv()*Rotation.from_matrix(rot)).magnitude())
            success=shift<.0005 and angle<np.deg2rad(.5)
            results.append(dict(index=idx,q=angles.tolist(),px_err_m=shift,angle_rad=angle,success=bool(success),
                gap=self.margins(angles)if success else None,evals=solved.nfev))
        return results

def main(destination):
    seqs={k:Kinematics(k)for k in arm.ARMS}
    samples={k:mv[0]for k,h,n,t,c,mv,res in map(json.loads,(root/'raw593.jsonl').read_text().splitlines())if mv and mv[0]['phase']=='clear'}
    anchors=[];cache={}
    for datum in json.load(open(root/'raw594.json')):
        k=datum['key']
        if k not in samples:continue
        m=samples[k];side=m['arm'];i=arm.ARMS.index(side)
        old,new=[np.reshape(datum[f],(2,8))[i]for f in ('old','new')]
        end=old.copy();end[:3]=np.array(m['xyz'])+[0,0,arm.PAD]
        d=dict(uid=k,side=side,group=datum['group'],changed=datum['changed'])
        for title,pose in [('original',old),('partial',new),('full',end)]:
            target=(side,*pose[:7])
            if target not in cache:cache[target]=seqs[side].solve(pose)
            d[title]=cache[target]
        anchors.append(d)
        print(len(anchors),k,len(cache),[(f,sum(v['success']for v in d[f]))for f in ('original','partial','full')],flush=True)
    assert len(anchors)==27
    with Path(destination).open('x')as f:json.dump(anchors,f,allow_nan=False)
if __name__=='__main__':main(sys.argv[1])
