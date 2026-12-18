"""Exercise the decision rule and real dispatch loop without loading the simulator."""
import ast
import hashlib
import types
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import patch
from airdive_joint import hold_probe
from scripts.verify_hold_recheck import report
import unittest
from concurrent.futures import Future, CancelledError
from airdive_joint.hold_recheck import before_repeat, timing

class Replay:
    """Only the replay harness knows its publication time. No wait counts as physical control."""

    def __init__(self, start, published, *, error=None, check_cost=0.0, oversleep=0.0):
        self.t = start
        self.published = published
        self.error = error
        self.check_cost = check_cost
        self.oversleep = oversleep
        self.waits = 0

    def now(self):
        return self.t

    def done(self):
        self.t += self.check_cost
        return self.t >= self.published

    def exception(self):
        assert self.t >= self.published
        return self.error

    def await_one(self, future, timeout):
        assert self is future and timeout > 0
        self.waits += 1
        self.t = min(self.t + timeout, max(self.published, self.t)) + self.oversleep

    def check(self, last, **kwargs):
        return before_repeat(self, last=last, now=self.now, await_one=self.await_one, **dict({'holds': 1, 'steps': 1}, **kwargs))

class Test(unittest.TestCase):

    def test_ready(self):
        f = Future()
        f.set_result('rank')
        r = before_repeat(f, last=0.0, holds=1, steps=1, now=lambda: 0.014)
        self.assertEqual((r.action, r.reason), ('rank', 'already_ready'))
        self.assertEqual(f.result(), 'rank')
        self.assertEqual(timing(r, 0.02)['earliest'], 0.05)

    def test_complete_during_interval(self):
        f = Replay(0.016, 0.018)
        r = f.check(0)
        self.assertEqual((r.action, r.reason, r.at), ('rank', 'became_ready', 0.018))
        self.assertEqual(f.waits, 1)

    def test_unready(self):
        for t in [0.025001, 0.04, 0.072, float('inf')]:
            f = Replay(0.016, t)
            r = f.check(0)
            self.assertEqual((r.action, r.reason, r.at), ('hold', 'pending', 0.025))
            self.assertEqual(timing(r, r.at)['earliest'], 0.05)

    def test_errors(self):
        with self.assertRaises(TimeoutError):
            Replay(0.016, 0.018, error=TimeoutError('model')).check(0)
        with self.assertRaises(ValueError):
            Replay(0.016, 0.016, error=ValueError('parse')).check(0)
        f = Future()
        f.cancel()
        with self.assertRaises(CancelledError):
            before_repeat(f, last=0.0, steps=1, holds=1, now=lambda: 0.016)

    def test_offpath(self):
        for kwargs, status in [({'done': True}, 'none'), ({'committed': True}, 'none'), ({'steps': 2}, 'unchanged'), ({'steps': 0, 'holds': 0}, 'unchanged')]:
            f = Replay(0.016, 0.019)
            self.assertEqual(f.check(0, **kwargs).action, status)
            self.assertEqual(f.waits, 0)

    def test_overheads(self):
        f = Replay(0.016, 0.0249, check_cost=0.0002)
        self.assertEqual(f.check(0).reason, 'late_check')
        f = Replay(0.016, 0.024, oversleep=0.03)
        self.assertEqual(f.check(0).action, 'review')
        check = Replay(0.016, 0.02).check(0)
        self.assertAlmostEqual(timing(check, 0.052)['late'], 0.002)
        self.assertEqual(timing(check, 0.05)['late'], 0.0)

    def test_first_hold_and_cadence(self):
        f = Replay(0.016, 0.018)
        self.assertEqual(f.check(None).action, 'unchanged')
        self.assertEqual(f.waits, 0)
        self.assertAlmostEqual(timing(f.check(0.001), 0.04)['earliest'], 0.051)

    def test_observation_invariance(self):
        self.assertEqual(Replay(0.016, 0.034).check(0), Replay(0.016, 2.0).check(0))
        self.assertEqual(Replay(0.016, 0.016).check(0), Replay(0.016, 0.011).check(0))

def load(target, src, names):
    path = Path(__file__).resolve().parents[1] / src
    tree = ast.parse(path.read_text(), str(path))
    tree.body = [n for n in tree.body if getattr(n, 'name', '') in names]
    assert len(tree.body) == len(names)
    exec(compile(tree, str(path), 'exec'), vars(target))

def case(flag, published, observation=0.015):
    events = []
    ticker = Replay(100.0, 100.0 + published)

    def advance(dt):
        ticker.t += dt

    class Space(float):

        def copy(self):
            return Space(self)

    class Raw:

        def get_sim_state(self):
            return S(tobytes=lambda: b'inert-unit-test')

        def step(self, cmd):
            neutral = cmd == [0.0] * 6 + [-1.0]
            begin = ticker.t
            advance(observation)
            events.append((begin, ticker.t, neutral))
            return ({'robot0_eef_pos': Space(0.0 if neutral else 0.002)}, 0, not neutral, None)

    class Shell:
        _env = Raw()
        steps = 0
        max_steps = 300
        _wrapped_images = False

        def reset(self):
            return S(instruction='inert unit input')

        def close(self):
            pass

        def result(self):
            return dict(success=events and (not events[-1][2]))

        def proprio(self):
            return {'right': S(xyz=Space(0))}
    lib = S(make=lambda: Shell(), _sensors=lambda a, b: a)

    class DummyServo:

        def __init__(self, env, start, moves):
            self.env = env
            self.start = start
            self.moves = moves
            self.done = False

    def act(obs, servo, instruction):
        advance(0.016)
        servo.moves.append({'steps': 1, 'start_ms': 1000 * (ticker.t - servo.start)})
        servo.env._env.step([1.0] + [0.0] * 6)
        servo.env.steps += 1
        return True

    def advance_preview(*a):
        advance(0.02)
        return (None, {})

    class Immediate:

        def __init__(self, max_workers):
            assert max_workers == 1

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def submit(self, fn, *a):
            assert fn is mod._predict
            reply, at, _ = fn(*a)

            def get():
                ticker.t = max(ticker.t, ticker.published)
                return (reply, at, 1000 * (ticker.published - 100))
            ticker.result = get
            return ticker
    np = S(linalg=S(norm=abs), array=list)
    ev = S(Continuation=DummyServo, SKILLS={'test': S(handle=act)}, preposition=lambda *a: advance(0.016), ranked=lambda reply: ['test'], time=S(perf_counter=ticker.now, sleep=advance), np=np)
    load(ev, 'airdive_v2/evaluate.py', {'Clock'})
    mod = types.ModuleType('stub')
    vars(mod).update(perf_counter=ticker.now, libero=lib, evaluate=ev, assess=advance_preview, groceries=S(items=lambda t: []), PlanningError=TypeError, ThreadPoolExecutor=Immediate, np=np, sha256=hashlib.sha256)
    load(mod, 'airdive_joint/libero_overlap.py', {'episode', 'declined', '_predict', '_hold', '_choose_order'})
    used = []
    w = S(predict=lambda t: used.append(t))
    d = {}

    def stopwatch(obj, f, origin, report):
        assert f is ticker
        init(obj, f, origin, report, now=ticker.now, block=lambda seq, timeout: ticker.await_one(seq[0], timeout))
    init = hold_probe.Poll.__init__
    with patch.object(hold_probe.Poll, '__init__', stopwatch):
        with hold_probe.observe(mod, d, flag):
            r = mod.episode({}, w, True, registry='transfer', dispatch='overlap')
    assert used == ['inert unit input']
    assert d['hold_clock']['submitted'] == 1
    assert mod.ThreadPoolExecutor is Immediate
    r['starts'] = [a for a, _, _ in events]
    out = dict(changed=sum((p['reason'] == 'became_ready' for p in d['hold_clock']['polls'])))
    return (r, out)

class TestNativePath(unittest.TestCase):

    def test_recheck(self):
        a, d = case(False, 0.053)
        b, e = case(True, 0.053)
        self.assertEqual((a['holds'], b['holds']), (2, 1))
        self.assertEqual((d['changed'], e['changed']), (0, 1))
        for row in (a, b):
            x = row['starts']
            self.assertTrue(all((v - u >= 0.05 - 1e-09 for u, v in zip(x, x[1:]))))

    def test_exhaustion(self):
        for enabled in (False, True):
            row, detail = case(enabled, 42)
            self.assertEqual((row['holds'], row['steps'], row['decision']), (300, 300, 'no_dispatch'))
            self.assertIsNone(row['first_motion_ms'])
            self.assertIsNone(row['decision_ms'])
            self.assertEqual(row['policy_s'], 42.0)

    def test_others(self):
        for flag in (False, True):
            for available in (0.0, 0.02, 0.05, 0.085, 0.16):
                row, d = case(flag, available)
                self.assertEqual(row['decision'], 'ranked')
                self.assertGreaterEqual(row['policy_s'], available)
                self.assertIsNotNone(row['first_motion_ms'])

class TestPublishedEvidence(unittest.TestCase):

    def test_command_is_not_motion(self):
        data = report()
        self.assertEqual(data['cold_first_pair']['A']['progress_ms']['missing'], 1)
        self.assertEqual(data['cold_first_pair']['B']['changed'], 0)
        a, b = (data['both_warm'][key] for key in 'AB')
        self.assertEqual((a['holds'], b['holds']), (8, 4))
        self.assertEqual((a['solved'], b['solved']), (4, 4))
        self.assertEqual(b['task_command_ms']['solved_within_100ms'], 4)
        for row in (a, b):
            for key in ('first_motion_ms', 'progress_ms'):
                self.assertEqual(row[key]['solved_within_100ms'], 0)
        self.assertAlmostEqual(data['paired_progress_warm']['median_b_minus_a_ms'], -49.76, places=2)
if __name__ == '__main__':
    unittest.main()
