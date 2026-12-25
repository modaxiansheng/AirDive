"""A single RGB-D drawer proposal and closed-loop pull."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import os
from time import perf_counter
from unittest.mock import patch
import numpy as np
import cv2
from airdive.geometry import crop
from airdive.control import Servo
from airdive.planner import PlanningError,Stream
from airdive_kitchen import sensor
from scripts import fixture_routes as geom,kitchen_surface as surface

_original = surface.fingerprint


def fingerprint():
    return sha256(bytes.fromhex(_original())+Path(geom.__file__).read_bytes()+Path(__file__).read_bytes()).hexdigest()


def candidates(frame, base, basis, side):
    world,valid=crop(frame,(0,0,1000,1000))
    relative=(world-base)@basis
    x,y,z=relative.transpose(2,0,1)
    h,w=x.shape
    valid &= (x>-.12)&(x<.85)&(abs(y)<.85)&(z<-.01)&(z>-.60)
    if side:
        valid &= y*side>0.
    raised=np.zeros_like(valid)
    for k in (5,9,14,20,28):
        mask=valid[:-2*k]&valid[k:-k]&valid[2*k:]
        for other in (x[:-2*k],x[2*k:]):
            diff=other-x[k:-k]
            mask &= (diff>.013)&(diff<.092)
        raised[k:-k]|=mask
    connected=cv2.morphologyEx(raised.astype("uint8"),cv2.MORPH_CLOSE,np.ones((2,4),np.uint8))
    n,_,stats,_=cv2.connectedComponentsWithStats(connected)
    for i in range(1,n):
        u,v,dx,dy,npt=stats[i]
        if dx<2*dy or dx<12 or dy<2 or npt<35:
            continue
        # A clipped bar lacks a measurable centre and may be only a partial handle.
        if u<=1 or v<=1 or u+dx>=w-1 or v+dy>=h-1:
            continue
        coords=np.array([u-5,v-4,u+dx+5,v+dy+4])*1000/[w,h,w,h]
        box=np.clip(np.rint(coords),0,1000).astype(int).tolist()
        try:
            rail=geom.fit_rail(frame,box)
        except PlanningError:
            continue
        if rail.inward@basis[:,0]>.88:
            yield rail,box


def choose(items,hint):
    if not items:
        raise PlanningError("no supported drawer handle")
    if len(items)==1:
        return items[0]
    if hint is None:
        raise PlanningError("ambiguous handle")
    def distance(item):
        return float(np.linalg.norm(np.reshape(item[1],(2,2)).mean(0)-np.reshape(hint,(2,2)).mean(0)))
    return min(items,key=distance)


def rollout(env,obs,planner,mode,max_plans):
    servo=Servo(env,env.start,[])
    detail=dict(at_step=0,instruction=obs.instruction)
    trace=Stream()
    failure=None
    try:
        intent=geom.parse(obs.instruction)
        if intent.name!="drawer_pull":
            raise PlanningError("not a drawer pull")
        side=-1 if "right" in intent.source else 1 if "left" in intent.source else 0
        view=sensor.viewpoint(env,obs)
        base,basis,point,direction,elevation,distance=view
        # Rotate the same hand-relative RGB-D camera to see the fascia face-on.
        view=base,basis,point,direction,-11.,distance
        with patch.object(sensor,"viewpoint",return_value=view):
            frame,_,_=sensor.observe(env,obs,width=448,rows=448)
        detail["camera_ms"]=1000*(perf_counter()-env.start)
        if "AIRDIVE_FRAME" in os.environ:
            np.savez(os.environ["AIRDIVE_FRAME"],rgb=frame.rgb,depth=frame.depth,K=frame.K,T=frame.T,base=base,basis=basis)
        trace=Stream()
        query="grab the handle of "+intent.source
        detail.update(query=query)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(planner.predict,frame.rgb,query,[],trace)
            items=list(candidates(frame,base,basis,side))
            detail["handles"]=[box for rail,box in items]
            detail["geometry_ms"]=1000*(perf_counter()-env.start)
            if len(items)==1 and mode=="stream":
                # Apply the same high open-hand approach that the final pull requires.
                rail=items[0][0]
                geom.preapproach(servo,rail)
                detail["preapproach"]=True
            try:
                hint=future.result().source
            except PlanningError as exc:
                detail["grounding_failure"]=str(exc)
                hint=None
        detail["model_source"]=hint
        if not items and hint:
            rail=geom.fit_rail(frame,hint)
            local=basis.T@(rail.point-base)
            if (side and side*local[1]<=0) or rail.inward@basis[:,0]<.88:
                raise PlanningError("handle direction does not match")
            items=[(rail,hint)]
        rail,selected=choose(items,hint)
        detail.update(selected=selected,width=rail.width,projection=rail.projection,
                      point=rail.point.tolist(),inward=rail.inward.tolist(),yaw=rail.yaw)
        geom.pull_drawer(servo,rail,approached=detail.get('preapproach',False))
    except PlanningError as exc:
        failure=detail["rejected"]=str(exc)
    detail.update(asdict(trace))
    detail["start_ms"]=1000*(detail.pop("started")-env.start)
    return dict(result=env.result(),steps=env.steps,budget=env.max_steps,
                seconds=perf_counter()-env.start,
                first_move_ms=servo.log[0]["start_ms"] if servo.log else None,
                plans=[detail],moves=servo.log,failure=failure,auxiliary_rgbd=True)


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and len(os.sched_getaffinity(0))<=2
    with patch.object(surface,"rollout",rollout),patch.object(surface,"fingerprint",fingerprint):
        surface.main()

