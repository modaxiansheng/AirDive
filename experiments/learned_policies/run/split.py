"""The split control: "move above the target, but the target comes from the first picture".
It IS look.look (file unchanged): same uncover move, same rule for the target, same crossing height, same 10 cm, same tolerances, every step counted.
Only the picture handed to the localisation is another one. look.look already renders the first picture before any move (obs=env.observe(): agentview RGB-D, 384x384);
here the overhead picture is replaced by what Geometry uses without a look (branch K of xfer/skill.py): that first picture as it is for bowls, projected to the top view (sensor.project) for groceries.
No target in the first picture: as in the look branch, the arm goes back to its start pose, the steps count, the VLA takes over."""
from unittest.mock import patch
import look,sensor
def first(env,obs):return obs if 'bowl' in obs.instruction.lower() else sensor.project(obs)
def split(env,save=None):
    with patch.object(look.view,'overhead',first):rec=look.look(env,save)
    rec['picture']='first'
    if 'shot_step' in rec:rec['shot_step']=0      # look.look writes the step of the overhead picture; this one is from before the first move
    return rec
