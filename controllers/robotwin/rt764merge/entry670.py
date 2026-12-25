"""Single-job composition. Keep language routing separate from the environment identity."""
import json, sys
from pathlib import Path
from unittest.mock import patch

import entry559, entry571, without_worker as lite, canphrase, carry, twin_F

def choose(instruction):
    if lite.select(instruction):return 'two_body_flank'
    spec=canphrase.parse(instruction,twin_F.parse472)
    return 'guarded_lateral' if carry.relevant(spec) else 'base'

def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    action=choose(obs.instruction)
    control=entry571 if action=='guarded_lateral' else entry559
    result=control.rollout(env,obs,planner,mode,max_plans,save_frame)
    if action=='guarded_lateral' and (result.get('recovery_route')!='lateral' or not result.get('carry571')):
        raise RuntimeError('unconfirmed lateral transfer route')
    if action=='two_body_flank' and result.get('recovery_route')!='two_body_flank':
        raise RuntimeError('unconfirmed simultaneous dual grip route')
    return dict(result,dispatch670=action)

def main():
    twin=entry559.twin
    jobs=Path(sys.argv[sys.argv.index('--jobs')+1])
    rows=[json.loads(line) for line in jobs.read_text().splitlines() if line.strip()]
    if len(rows)!=1:raise RuntimeError('single job required')
    if '--weights' not in sys.argv:raise RuntimeError('require existing local weights argument')
    twin.cv2.setNumThreads(1)
    with patch.object(twin.robotwin,'_action',twin.action),patch.object(twin.run,'rollout',rollout),lite.dispatch(twin.run,rows[0]):
        twin.run.main()
