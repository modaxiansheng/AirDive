import numpy as np
from geometryK import assess,clear_volume,hand_clear,open_clear
def route(v,pc,o,R):
 ep=o['endpoint'];axis=np.r_[ep['front_normal'],0.];axis=axis/np.linalg.norm(axis);goal=np.array(o['goal'])
 t=assess(v);floor=t['table']*.001
 shelf=max((x for x in t['upper']if x['free']and x['span'][0]>=250 and x['span'][1]>=330),key=lambda x:x['z'])
 z=shelf['z']*.001
 offset=np.array([0.,0.,goal[2]-floor])
 src=goal-offset;dest=np.r_[ep['slot'],z+.025]
 start=dest-axis*(ep['distance']*.001+.120);release=dest-[0.,0.,.019]
 d=np.linalg.norm(pc[:,:2]-src[:2],axis=1);h=pc[:,2]-floor
 region=(d<=.066)&(h>.004)&(h<.38)
 radius=d[region].max()+.005;height=h[region].max()
 gap=d[(d>.066)&(h>.004)&(h<.38)].min()-radius
 r=dict(floor=floor,z=z,radius=radius,height=height,old=[o['radius'],o['height']],gap=gap,n=region.sum(),offset=offset,checks=[])
 cloud=pc[~region]
 ztop=pc[(np.linalg.norm(pc[:,:2]-dest[:2],axis=1)<radius)&(pc[:,2]>z+.006),2]
 if len(ztop)<12:return dict(r,reason='unseen overhead')
 window=ztop.min()-z-height
 up=min(.025,.5*window)
 if up<.006:return dict(r,reason='inadequate room')
 r.update(up=up,window=window)
 dest[2]=start[2]=z+up
 for back in np.arange(0.,.0401,.005):
  first=src+np.array([0.,0.,.035]);edge=first-axis*back
  high=edge+[0.,0.,start[2]-edge[2]]
  path=[src,first,edge,high,start,dest,release]
  checks=[(clear_volume(cloud,u,w,radius,height),hand_clear(cloud,u+offset,w+offset,R))for u,w in zip(path,path[1:])]
  r['checks'].append(dict(back=back,path=np.asarray(path)+offset,results=checks))
 r['withdraw']=[open_clear(cloud,a+offset,b+offset,R)for a,b in ((release,dest),(dest,start))]
 return r
