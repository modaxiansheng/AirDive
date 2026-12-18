"""Synthetic dispatch and action receipts. No simulator or model is started."""
import json
import struct
import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from airdive_joint import physical, runner


TEXT = "open the drawer"
REQUEST = sha256(TEXT.encode()).hexdigest()


def receipt(ranked=False):
    """One command followed by a successful two-millimeter approach."""
    payload = struct.pack("<7d", 0.4, 0, 0, 0, 0, 0, -1)
    reply = dict(scores=dict(A=.15, B=.1, C=.7, D=.05), route="fixtures",
                 request_ms=2. if ranked else 18., model_ms=1.)
    order = ["groceries", "bowls", "fixtures", "compound"]
    if ranked:
        order.insert(0, order.pop(2))
    return dict(
        job={}, mode="reuse-ready", registry="transfer", dispatch="overlap",
        drawer_cache={}, ready_only=True, holds=0, online=True, model_ran=True,
        instruction=TEXT, requests=[REQUEST], model_used_for_dispatch=ranked,
        model=reply if ranked else None, shadow_model=None if ranked else reply,
        request_start_ms=.2, model_ready_ms=2.3 if ranked else 18.3,
        decision_ms=3., ready_checks=[dict(ready=ranked, at_ms=2.7)],
        decision="ranked" if ranked else "fixed_pending",
        dispatch_order=order, attempted=order[:1],
        steps=1, budget=300, native_commands=[["<f8", [7], payload.hex()]],
        native_sha=sha256(payload).hexdigest(), gripper_done=[[.03, .03, True]],
        trace=dict(columns=physical.COLUMNS, origin_m=[0., 0., 0.],
                   values=[[1, 10., 15., .002, 0., 0., 2., 2., 2., 2., "approach"]]),
        moves=[dict(at_step=0, phase="approach", xyz=[.02, 0., 0.], steps=1)],
        result=dict(success=True), control_end_ms=16., post_control_wait_ms=4.,
        policy_s=.02, full_s=1., first_motion_ms=14.99, first_phase="approach",
        source_prefix=dict(prefix_steps=0), prefix_gap_ms=None,
        same_step_reuse=0, second_feedback_ms=None,
        early_motion={str(t): dict(count=1, path_mm=2., net_mm=2., first_target_gain_mm=2.)
                      for t in (100, 250, 500)})


class ReceiptTests(unittest.TestCase):
    def test_pending_and_ranked(self):
        for ranked in (False, True):
            with self.subTest(ranked=ranked):
                result = physical.read_result(json.dumps(receipt(ranked)), {})
                self.assertEqual(result["status"], "scored")
                self.assertTrue(result["success"])
                self.assertIs(result["ranked"], ranked)
                self.assertEqual(result["task_progress_ms"], 15.)

    def test_reject_inconsistent_receipts(self):
        cases = [
            ("native-outcome", ("result", "success"), False),
            ("native-count", ("native_commands",), []),
            ("command-digest", ("native_sha",), "0" * 64),
            ("single-request", ("requests",), []),
            ("single-request", ("requests",), [REQUEST, REQUEST]),
            ("single-request", ("instruction",), "close the drawer"),
            ("gate-count", ("ready_checks",), []),
            ("gate-decision", ("ready_checks", 0, "ready"), True),
            ("scores", ("shadow_model", "scores", "A"), 20.),
            ("request-clock", ("shadow_model", "request_ms"), 1000.),
        ]
        for error, path, value in cases:
            with self.subTest(error=error, path=path, value=value):
                row = target = receipt()
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaisesRegex(ValueError, error):
                    physical.read_result(json.dumps(row), {})

    def test_gate_cannot_use_a_later_reply(self):
        row = receipt(ranked=True)
        row["ready_checks"][0]["at_ms"] = 1.
        with self.assertRaisesRegex(ValueError, "premature-result"):
            physical.read_result(json.dumps(row), {})


class RunnerTests(unittest.TestCase):
    def run_stub(self, ready=None, requests=1, gates=1):
        planner = object.__new__(runner.Planner)
        planner.proc = SimpleNamespace(poll=lambda: None)
        planner.info = dict(ready=True, model="Qwen3.5-4B", gpu="mock")
        planner.predict = predict = Mock(return_value=receipt(True)["model"])
        choose = runner.snapshot.original._choose_order
        future = Mock()
        future.done.return_value = ready

        def measure(job, worker, *args, **kwargs):
            arm = SimpleNamespace(xyz=np.zeros(3))
            env = SimpleNamespace(proprio=lambda: {"right": arm}, _env=SimpleNamespace(step=None))
            runner.ev.Clock(env, True)
            for _ in range(requests):
                future.result.return_value = (worker.predict(TEXT), 0, 0)
            if ready is not None:
                for _ in range(gates):
                    _, used = runner.snapshot.original._choose_order(future, require_reply=False)
                    self.assertIs(used, ready)
            return dict(steps=0, budget=300, native_sha=sha256(b"").hexdigest(),
                        result=dict(success=False))

        try:
            with patch.object(runner.telemetry, "measure", measure):
                row = runner.episode({}, planner, "reuse-ready")
        finally:
            self.assertIs(planner.predict, predict)
            self.assertIs(runner.snapshot.original._choose_order, choose)
            self.assertEqual(predict.call_count, min(1, requests))
        self.assertEqual(row["requests"], [REQUEST])
        return row["ready_checks"], future

    def test_observer_samples_readiness_once_without_waiting(self):
        for ready in (False, True):
            with self.subTest(ready=ready):
                checks, future = self.run_stub(ready)
                future.done.assert_called_once_with()
                self.assertEqual(future.result.call_count, int(ready))
                self.assertEqual(len(checks), 1)
                self.assertIs(checks[0]["ready"], ready)
                self.assertGreaterEqual(checks[0]["at_ms"], 0.)

    def test_direct_route_has_a_request_but_no_gate(self):
        checks, future = self.run_stub()
        self.assertEqual(checks, [])
        future.done.assert_not_called()
        future.result.assert_not_called()

    def test_reject_missing_or_repeated_request_and_repeated_gate(self):
        with self.assertRaisesRegex(RuntimeError, "incomplete live request"):
            self.run_stub(requests=0)
        with self.assertRaisesRegex(RuntimeError, "single live request"):
            self.run_stub(requests=2)
        with self.assertRaisesRegex(RuntimeError, "unexpected ordering gate"):
            self.run_stub(False, gates=2)


if __name__ == "__main__":
    unittest.main()
