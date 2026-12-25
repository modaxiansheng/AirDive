"""Validate one-bottle identity before sending a single action."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import shoulder,compose559
need=shoulder.need
@contextmanager
def recover(events):
    execute=compose559.execute
    with shoulder.recover(events):
        source=shoulder.islands.source
        def checked(h,obs,noun,box,prior,compatible,previous_filter=lambda p: True):
            chosen=source(h,obs,noun,box,prior,compatible,previous_filter)
            if noun!='bottle':return chosen
            event=dict(type='shoulder_agreement',primary=chosen.xy.tolist())
            events.append(event)
            witness=shoulder.cylinder(obs,box,h,compatible,previous_filter)
            dist=float(np.linalg.norm(chosen.xy-witness.xy))
            height=float(abs(chosen.height-witness.height))
            event.update(witness=witness.xy.tolist(),distance_m=dist,height_diff_m=height)
            need(dist<.012 and height<.012,'conflicting bottle silhouettes')
            return chosen
        def scoped(frame,servo,recipe,detail,index,visual,previous):
            if recipe.op not in ('oscillate','place') or recipe.items != ('bottle',):
                return execute(frame,servo,recipe,detail,index,visual,previous)
            detail['source_checks']=events
            with patch.object(shoulder.islands,'source',checked):
                return execute(frame,servo,recipe,detail,index,visual,previous)
        with patch.object(compose559,'execute',scoped):
            yield
