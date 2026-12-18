"""Persist only evaluated public sensors alongside the original RGB files.

The capture hook copies observations before the original RGB callback. All
compression, hashing and file writes happen after the measured rollout.
"""
from __future__ import annotations
import os
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import json

import numpy as np

from airdive import run

_one=run.one

def copy_frame(obs):
    names=sorted(obs.arms)
    return dict(instruction=np.array(obs.instruction), table_z=np.array(obs.table_z),
                depth=obs.camera.depth.copy(), K=obs.camera.K.copy(), T=obs.camera.T.copy(),
                names=np.asarray(names), xyz=np.stack([obs.arms[n].xyz for n in names]),
                opening=np.array([obs.arms[n].opening for n in names]))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(folder,trial,frames):
    folder.mkdir(parents=True,exist_ok=True)
    entries=[]
    for i,frame in enumerate(frames):
        stem=f'{trial}-{i}'
        path=folder/(stem+'.npz')
        tmp=folder/(stem+'.part')
        with tmp.open('wb') as fp:
            np.savez_compressed(fp,**frame)
        tmp.replace(path)
        rgb=folder.parent/(stem+'.png')
        entries.append(dict(index=i,depth_sha256=digest(path),rgb_sha256=digest(rgb)))
    index=folder/(trial+'.frames.json')
    tmp=index.with_suffix('.part')
    tmp.write_text(json.dumps(entries,indent=2,allow_nan=False)+'\n')
    tmp.replace(index)
    return digest(index)


def one(job,planner,args,trial):
    if not args.frames:
        return _one(job,planner,args,trial)
    folder=Path(os.environ['AIRDIVE_OBS_DIR']).resolve()
    if folder!=args.output.resolve()/'frames':
        raise RuntimeError('Sensor sidecar must be adjacent to the run files')
    frames=[]
    measure=run.rollout
    def wrapped(env,obs,planner,mode,max_plans,capture):
        def capture_both(i,current):
            if i!=len(frames):
                raise ValueError('nonsequential public observations')
            frames.append(copy_frame(current))
            capture(i,current)
        return measure(env,obs,planner,mode,max_plans,capture_both)
    with patch.object(run,'rollout',wrapped):
        data=_one(job,planner,args,trial)
    if len(frames)!=len(data['plans']):
        raise RuntimeError('observation and proposal counts differ')
    data['frame_index_sha256']=dump(folder,trial,frames)
    return data
