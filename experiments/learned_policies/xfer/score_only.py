"""Simulator truth goes to an evaluator-only buffer; the policy has no access to this object."""
import numpy as np
class Watch:
    def __init__(self,n):
        self.n=n
        self.target,self.ref=n.obj_of_interest
        assert self.ref in ('plate_1','basket_1','wooden_tray_1')
        self.data=n.sim.data;self.ids=n.env.obj_body_id;self.rows=[]
        names={self.ids[k]:k for k in (self.target,self.ref)}
        model=n.sim.model;self.robot=set()
        for i,b in enumerate(model.body_parentid):
            nm=model.body_id2name(i) or ''
            if nm.startswith(('gripper0_','robot0_')) or int(b) in self.robot:self.robot.add(i)
            if i>0 and int(b) in names:names[i]=names[int(b)]
        self.geom={i:names.get(int(b),'robot'if int(b)in self.robot else None) for i,b in enumerate(model.geom_bodyid)}
    def tick(self):
        d=self.data
        xyz=d.body_xpos[self.ids[self.target]].copy()
        rot=d.body_xmat[self.ids[self.target]].reshape(3,3)
        zero=d.body_xpos[self.ids[self.ref]].copy()
        relative=xyz-zero
        on=by=False
        for k in range(int(d.ncon)):
            x=d.contact[k];s=(self.geom[int(x.geom1)],self.geom[int(x.geom2)])
            if self.target in s:
                on|=self.ref in s;by|='robot'in s
        self.rows.append(np.r_[xyz,rot[:,2],relative,float(on),float(by),zero])
