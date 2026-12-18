"""Exclude only image points connected to the visible elevated wrist."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from . import libero_pose_reach as stride

sparse=stride.sparse_obstacles


def external(points,origin):
    """Keep unconnected nearby surfaces. The gripper starts open and above the desk."""
    d=points-origin
    radius=np.linalg.norm(d[:,:2],axis=1)
    local=np.flatnonzero((radius<.074)&(d[:,2]>=-.027)&(d[:,2]<.14))
    if len(local)<6:
        return points,0
    near=d[local]
    anchors=(near[:,2]>=.045)&(radius[local]<.065)
    if np.count_nonzero(anchors)<3:
        return points,0
    # Join adjacent sparse RGB-D samples. Disconnected points remain hazards.
    tree=cKDTree(near)
    graph=tree.sparse_distance_matrix(tree,.016,output_type="coo_matrix")
    count,label=connected_components(graph,directed=False)
    seeded=np.bincount(label[anchors],minlength=count)>=3
    drop=local[seeded[label]]
    keep=np.ones(len(points),dtype=bool)
    keep[drop]=False
    return points[keep],len(drop)


def episode(job,planner,pace,*,registry,dispatch):
    stat={}
    def scene(obs):
        cloud=sparse(obs)
        pos=obs.arms["right"].xyz
        obstacles,count=external(cloud,pos)
        rel=obstacles-pos
        layers=(rel[:,2]>=-.045)&(rel[:,2]<=.018)
        radii=np.linalg.norm(rel[:,:2],axis=1)
        stat.update(inputs=len(cloud),wrist=count,
                    residual=int(np.count_nonzero(layers&(radii<.052))))
        return obstacles
    with patch.object(stride,"sparse_obstacles",scene):
        r=stride.episode(job,planner,pace,registry=registry,dispatch=dispatch)
    r["source_prefix"].update(stat)
    return r


def fingerprint(*args,**kw):
    return sha256(bytes.fromhex(stride.fingerprint(*args,**kw))+Path(__file__).read_bytes()).hexdigest()
