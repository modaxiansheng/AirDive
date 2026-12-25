"""Check that the initial support chain is complete before visiting any member."""
from unittest.mock import patch
from pathlib import Path
from hashlib import sha256
import compose559 as compose
from scripts import twin_eval as twin
import checksource,literal,overlap,support,shoulder, binding556
def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    original=compose.tower_preview
    initial=True
    def checked(frame,recipe):
        nonlocal initial
        preview,parts=original(frame,recipe)
        if initial:
            compose.need(preview['level']==0 and set(recipe.items)==set(parts),'incomplete initial chain')
            initial=False
        else:
            i=preview['level']
            compose.need(all(v in parts for v in recipe.items[i:i+2]),'current support or next object not observed')
        return preview,parts
    audit=[]
    with patch.object(compose,'tower_preview',checked),patch.object(compose,'binding',literal),checksource.recover(audit):
        record=compose.rollout(env,obs,planner,mode,max_plans,save_frame)
    record['audit569']=audit
    record['provenance569']={Path(m.__file__).name:sha256(Path(m.__file__).read_bytes()).hexdigest() for m in
        (checksource,literal,overlap,support,shoulder,binding556)}
    record['strict_sha']=sha256(Path(__file__).read_bytes()).hexdigest()
    return record
def main():
    twin.cv2.setNumThreads(1)
    with patch.object(twin.robotwin,'_action',twin.action),patch.object(twin.run,'rollout',rollout),overlap.overlap(twin.run):
        twin.run.main()
