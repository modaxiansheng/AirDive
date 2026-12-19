"""Unit checks for the standalone simulation controller. No simulator or model call."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from airdive.api import Arm, Observation
from airdive.adapters import robodojo
from airdive_lean import number_cards as n
from scripts.audit_number_cards import audit

HERE = Path(__file__).resolve().parent
TEXT = ("Press the two red buttons the required number of times according to the number cards, "
        "then press the blue button to confirm.")


def card(digit):
    image = np.full((48,48,3),225,np.uint8)
    cv2.putText(image,str(digit),(13,36),cv2.FONT_HERSHEY_DUPLEX,1.1,(25,)*3,2)
    return image


def parts(first=2,second=0):
    buttons = [n.Button((x,1,x+5,6), (x/1000-.2,.0,.8), c)
               for x,c in [(300,"blue"),(200,"red"),(100,"red")]]
    return buttons, [(np.array([.0,.05]),card(second)),(np.array([-.1,.05]),card(first))]


class Env:
    def __init__(self, success=True, limit=600, gap=.0):
        self.initial = Observation(TEXT, None, {
            'left':Arm(np.array([-.15,.1,.95]),1.),
            'right':Arm(np.array([.15,.1,.95]),1.)}, .75)
        self.arms = dict(self.initial.arms)
        self.gap = gap
        self.steps = 0
        self.max_steps = limit
        self.success = success
        self.homes = 0
        self.scored = False

    def proprio(self):
        return self.arms

    def _advance(self, target, home):
        assert not self.scored and self.steps < self.max_steps
        self.steps += 1
        if home:
            self.arms = self.initial.arms
        else:
            self.arms[target.arm] = Arm(np.asarray(target.xyz),self.gap)
        return self.steps == self.max_steps or home

    def step(self,target):
        return self._advance(target, False)

    def home(self):
        self.homes += 1
        return self._advance(None, True)

    def result(self):
        assert not self.scored
        self.scored = True
        return {"success":self.success,"score":100.0 if self.success else 0.0,
                "protocol":"robodojo_rgbd","home_steps":self.homes}


class Number(unittest.TestCase):
    def case(self,e,objects=None,review=True):
        if objects is None:
            objects=parts()
        with tempfile.TemporaryDirectory() as name, patch.object(n,"_objects",return_value=objects):
            out=Path(name)
            summary=n.run_number(e,e.initial,out,review=review)
            events=list(map(json.loads,(out/"number-events.jsonl").read_text().splitlines()))
            self.assertEqual(audit(out),json.loads(json.dumps(summary)))
        samples=[r for r in events if r["event"]=="feedback"]
        self.assertEqual([r["step"] for r in samples],list(range(e.steps+1)))
        self.assertTrue(all(set(r["opening"])==set(e.arms) for r in samples))
        self.assertNotIn("_advance",vars(e))
        return summary,events

    def test_adapter_methods(self):
        for name in ("_advance","result","proprio","step","home"):
            self.assertTrue(callable(getattr(robodojo.RoboDojo,name)))

    def test_zero_and_order(self):
        with patch.object(n,"_objects",return_value=parts(0,3)):
            seq=n.read_sequence(Env().initial,[])
        self.assertEqual([(x.colour,x.count) for x in seq],[("blue",1),("red",3),("blue",1)])

    def test_digit_templates(self):
        for i in range(10):
            self.assertEqual(n.review_pair(card(i),card(0)).counts,(i,0))

    def test_ambiguous(self):
        caps,crops=parts()
        crops[1]=crops[0]
        summary,_=self.case(Env(False),(caps,crops))
        self.assertEqual(summary["steps"],0)
        self.assertFalse(summary["success"])
        self.assertIsNone(summary["first_joint_dispatch_ms"])
        self.assertIsNone(summary["first_motion_ms"])

    def test_no_language_match(self):
        e=Env(False)
        e.initial.instruction="Move left"
        summary,_=self.case(e)
        self.assertEqual(summary["steps"],0)

    def test_commands_and_encoders(self):
        e=Env()
        summary,events=self.case(e)
        self.assertEqual(summary["strokes"],4)
        self.assertEqual(e.homes,1)
        self.assertTrue(summary["success"])
        self.assertLessEqual(summary["first_joint_dispatch_ms"],summary["first_motion_ms"])
        self.assertEqual([r["cap"] for r in events if r["event"]=="stroke"],[0,0,1,2])
        self.assertEqual([r["opening"]["left"] for r in events if r["event"]=="feedback"][:2],[1.,0.])
        self.assertEqual([r["opening"]["left"] for r in events if r["event"]=="feedback"][-1],1.)

    def test_native_failure_undistorted(self):
        summary,_=self.case(Env(False),review=False)
        self.assertEqual(summary["strokes"],4)
        self.assertFalse(summary["success"])
        self.assertEqual(summary["native"]["score"],0.)
        self.assertFalse(summary["review"])

    def test_stop_at_native_budget(self):
        e=Env(False,limit=3)
        summary,_=self.case(e)
        self.assertEqual(summary["steps"],3)
        self.assertEqual(e.homes,0)
        self.assertEqual(summary["strokes"],0)

    def test_gripper_guard(self):
        summary,events=self.case(Env(False,gap=.2))
        self.assertEqual(summary["stop"],"uncertain hover")
        self.assertFalse(any(r.get("phase")=="press" for r in events))

    def test_unsupported_height(self):
        caps,crops=parts()
        caps[2]=n.replace(caps[2],xyz=(-.1,0.,1.5))
        summary,events=self.case(Env(False),(caps,crops))
        self.assertEqual(summary["steps"],0)
        self.assertTrue(any(r.get("event")=="rejected" for r in events))

    def test_leave_adapter_intact_on_error(self):
        e=Env()
        with tempfile.TemporaryDirectory() as name,patch.object(n,"_objects",return_value=parts()):
            with patch.object(e,"step",side_effect=RuntimeError("simulator failure")):
                with self.assertRaisesRegex(RuntimeError,"simulator failure"):
                    n.run_number(e,e.initial,name)
            self.assertNotIn("_advance",vars(e))
            self.assertFalse(e.scored)
            self.assertFalse((Path(name)/"number.json").exists())

    def test_no_overwrite(self):
        e=Env()
        with tempfile.TemporaryDirectory() as name:
            (Path(name)/"number.json").touch()
            with self.assertRaises(FileExistsError):
                n.run_number(e,e.initial,name)
            self.assertEqual(e.steps,0)

    def test_auditor_rejects_tampered_motion(self):
        e=Env()
        with tempfile.TemporaryDirectory() as name,patch.object(n,"_objects",return_value=parts()):
            result=n.run_number(e,e.initial,name)
            result["first_motion_ms"]=0.
            (Path(name)/"number.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError,"motion time"):
                audit(name)

    def test_fresh_episode_required(self):
        e=Env()
        e.steps=1
        with self.assertRaises(ValueError):
            n.run_number(e,e.initial,HERE)


if __name__=="__main__":
    unittest.main()
