"""Keep upstream controls, patch only explicit lateral can transfers."""
import canphrase,carry,cylinder,staging
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import entry559 as upstream
twin=upstream.twin

def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    audit=[]
    with canphrase.install(obs.instruction,audit),staging.install(obs.instruction,audit):
        record=upstream.rollout(env,obs,planner,mode,max_plans,save_frame)
    record['carry571']=audit
    record['provenance571']={p.name:sha256(p.read_bytes()).hexdigest()for p in map(Path,[__file__,canphrase.__file__,carry.__file__,cylinder.__file__,staging.__file__])}
    return record

def main():
    twin.cv2.setNumThreads(1)
    with patch.object(twin.robotwin,'_action',twin.action),patch.object(twin.run,'rollout',rollout),upstream.overlap.overlap(twin.run):
        twin.run.main()
