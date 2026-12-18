"""Number-card development study with a confirmation after every entry.

Run as a module in a dedicated RoboDojo simulator process. The default controller
continues to use the general instruction-dependent confirmation rule.
"""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np

from airdive.geometry import choose_arm
from airdive.planner import PlanningError
from scripts import dojo_adaptive, dojo_buttons, dojo_feedback, dojo_sensors
from scripts.dojo_buttons import _objects


def button_sequence(obs, history):
    """Ground only explicit press commands. Defer on ambiguous objects or count labels."""
    text = " ".join(obs.instruction.lower().split()).strip(" .!")
    colours = re.findall(r"\b(red|blue|yellow|green) buttons?\b", text)
    if history or not colours or not re.match(r"^(?:please )?(?:press|tap|click) ", text):
        return ()
    counted = bool(re.search(r"\b(?:number|digit) cards?\b", text))
    if counted:
        if len(colours) != 2 or colours[0] == colours[1] or "confirm" not in text:
            return ()
    elif not re.fullmatch(r"(?:please )?(?:press|tap|click) (?:the )?\w+ button(?: once)?", text):
        return ()
    try:
        buttons, cards = _objects(obs, counted)
    except (PlanningError, np.linalg.LinAlgError):
        return ()
    targets = sorted((b for b in buttons if b.colour == colours[0]), key=lambda b:b.box[0])
    if not counted:
        return tuple(targets) if len(targets) == 1 else ()
    confirm = [b for b in buttons if b.colour == colours[1]]
    if len(confirm) != 1 or len(targets) != len(cards) or not cards:
        return ()
    if re.search(r"\b(?:two|2)\b", text) and len(targets) != 2:
        return ()
    # One nearby card per button, in visual reading order. Duplicate assignments
    # indicate an occlusion or ambiguity, so do not guess a count.
    used, sequence = set(), []
    for button in targets:
        distances = [np.linalg.norm(p - button.xyz[:2]) for p, _ in cards]
        nearest = int(np.argmin(distances))
        if nearest in used or distances[nearest] > .25:
            return ()
        used.add(nearest)
        count = cards[nearest][1]
        if count:
            sequence.append(replace(button, count=count))
        # Treat confirmation as the delimiter for each entered value.
        sequence.append(confirm[0])
    return tuple(sequence)


def execute(servo,obs,sequence):
    log=servo.env.events
    for i,button in enumerate(sequence):
        if servo.done:return
        xyz=np.asarray(button.xyz,dtype=float)
        if (xyz.shape!=(3,) or not np.isfinite([*xyz,obs.table_z]).all()
            or not .012<=xyz[2]-obs.table_z<=.155 or type(button.count)is not int
            or not 1<=button.count<=9):
            log.append(dict(press_reject='unsupported cap or count',index=i))
            return
        arm=choose_arm(obs,xyz)
        top=float(xyz[2])
        def seek(offset,phase,dwell,limit,eps):
            if servo.done:return
            z=max(obs.table_z+.005,top+offset)
            servo.move(arm,np.r_[xyz[:2],z],0.,0.,phase,dwell=dwell,limit=limit,tolerance=eps)
        def feedback():
            a=servo.env.proprio()[arm]
            return float(a.xyz[2]-top),float(np.linalg.norm(a.xyz[:2]-xyz[:2])),float(a.opening)
        seek(.067,'approach',5,36,.006)
        seek(.026,'prepare',3,12,.003)
        for j in range(button.count):
            if servo.done:return
            msg=dict(cap=i,arm=arm,stroke=j+1,requested=button.count,top_m=top,readings=[])
            log.append(msg)
            seek(.010,'hover',2,6,.002)
            if servo.done:return
            z,err,gap=feedback()
            if not np.isfinite([z,err,gap]).all() or err>.006 or gap>.09 or not .005<=z<=.016:
                msg['stop']='uncertain hover'
                seek(.067,'retract',2,14,.006)
                return
            # Move a few millimetres at a time. Stop the descent when measured
            # tracking is lost or contact forces start to separate the fingers.
            halted=False
            for dz in (.006,.002,-.002,-.006,-.009,-.009):
                seek(dz,'press',1,1,.002)
                if servo.done:return
                z,err,gap=feedback()
                if not np.isfinite([z,err,gap]).all():
                    msg['stop']='invalid hand feedback'
                    return
                msg['readings'].append([dz,z,err,gap])
                if err>.008 or gap>.20 or z<-.015:
                    halted=True
                    msg['stop']='lateral drift or spread'
                    break
                if gap>.045 or z-dz>.006:
                    msg['stop']='contact proxy'
                    halted=z>.009
                    break
            msg.setdefault('stop','bounded stroke')
            seek(.012,'clear cap',2,6,.003)
            seek(.026,'unpress',5,10,.0035)
            if servo.done:return
            z,err,gap=feedback()
            msg['returned']=[z,err,gap]
            if halted or not np.isfinite([z,err,gap]).all() or z<.018 or gap>.09 or err>.009:
                msg['aborted']=True
                seek(.067,'retract',2,14,.006)
                return
        seek(.067,'retract',2,14,.006)


class NumberServo(dojo_feedback.FeedbackServo):
    """Retain the original servo fallback on trials without a card plan."""

    def approach(self, obs, action, src):
        if self.env.buttons or self.env.align_plan is not None:
            return super().approach(obs, action, src)
        return dojo_adaptive.Servo.approach(self, obs, action, src)

    def finish(self, obs, plan, approach):
        if self.env.buttons or self.env.align_plan is not None or self.env.block_plan:
            return super().finish(obs, plan, approach)
        return dojo_adaptive.Servo.finish(self, obs, plan, approach)


def main(argv=None):
    code = sha256(bytes.fromhex(dojo_feedback.controller_hash()) +
                  Path(dojo_sensors.__file__).read_bytes() + Path(__file__).read_bytes()).hexdigest()
    with (patch.object(dojo_buttons, "button_sequence", button_sequence),
          patch.object(dojo_buttons, "execute_buttons", execute),
          patch.object(dojo_feedback.dojo_slot, "slot_plan", lambda obs, history: None),
          patch.object(dojo_feedback, "FeedbackServo", NumberServo),
          patch.object(dojo_feedback, "controller_hash", lambda: code),
          patch.object(dojo_sensors.run, "one", dojo_sensors.one)):
        return dojo_feedback.main(argv)


if __name__ == "__main__":
    main()
