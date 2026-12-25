"""Preserve the prior entry for all other instructions."""
from unittest.mock import patch
from time import perf_counter
import entry670, tray, tray_io

def choose(instruction):
    return 'two_sources_one_support' if tray.instructions(instruction) else entry670.choose(instruction)

original=entry670.rollout
def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    start=perf_counter()
    if not tray.instructions(obs.instruction):return original(env,obs,planner,mode,max_plans,save_frame)
    return tray_io.rollout(env,obs,planner,mode,max_plans,save_frame,start=start)

def main():
    with patch.object(entry670,'rollout',rollout):
        entry670.main()
