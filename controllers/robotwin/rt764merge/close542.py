"""Confirm the handle only after three equal-pose EE dwell commands.
This step does not authorize the hit. Lifting and visual checks are separate gates."""
import math
def judge(samples,pose,width):
    if not 1<=len(samples)<=3 or len(pose)!=3 or not all(map(math.isfinite,pose))or not .011<width<.044:
        return 'stop invalid inputs'
    for xyz,ap in samples:
        if len(xyz)!=3 or not all(map(math.isfinite,xyz))or not math.isfinite(ap)or not 0<=ap<=1:
            return 'stop nonfinite or invalid'
        if math.dist(xyz,pose)>.006:return 'stop pose drift'
        if ap<.025:return 'stop empty aperture'
    if len(samples)<3:return 'close at unchanged position'
    u,v=[z[1]for z in samples[-2:]]
    if abs(u-v)>.025:return 'stop still closing'
    if not .45*width/.09<v<1.8*width/.09:return 'stop inconsistent aperture'
    return 'allow guarded lift'
