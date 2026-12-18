"""Unit checks for deadline, missing observations, ordering and immutable data."""
from pathlib import Path
import hashlib
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import verify_frame_coverage as report
finally:
    sys.path.pop(0)


def mock_row(arm, time, success):
    return dict(arm=arm, first_motion_ms=time, success=success)


class EstimateTest(unittest.TestCase):
    def test_exact_interpolation(self):
        self.assertEqual(report.quantile([], .95), None)
        self.assertEqual(report.quantile([2], .95), 2)
        self.assertAlmostEqual(report.quantile([10, 20, 50, 100], .95), 92.5)
        self.assertAlmostEqual(report.quantile([100]+[0]*14, .95), 30.)

    def test_deadline_and_paired_changes(self):
        pairs = [(mock_row('A', 100., 1), mock_row('B', 100.000001, 1)),
                 (mock_row('A', 85., 0), mock_row('B', 75., 1)),
                 (mock_row('A', None, 1), mock_row('B', None, 0))]
        eligible = lambda r: r['success'] and r[report.MOTION] is not None and r[report.MOTION] <= 100
        self.assertEqual(report.outcomes(pairs, eligible),
                         dict(A=1, B=1, gained=1, lost=1, both=0, neither=1))

    def test_rosters_are_distinct(self):
        prior = {(t, e) for t in (0, 3, 5) for e in range(8, 13)}
        for panel in report.PANELS:
            roster = list(report.roster(panel))
            starts = {(t,e) for t,e,_ in roster}
            self.assertEqual(len(starts), 20)
            self.assertTrue(prior.isdisjoint(starts))
            self.assertEqual(sum(order=='AB' for _,_,order in roster), 10)
            prior.update(starts)


class SampleTest(unittest.TestCase):
    def setUp(self):
        self.panels = {'remaining': report.load()}
        self.rows = [r for pairs in self.panels.values() for pair in pairs
                     for r in sorted(pair, key=lambda item: item['order'])]

    def test_complete_sample(self):
        self.assertEqual(len(self.rows), 40)
        self.assertEqual(hashlib.sha256(report.CSV.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
                         report.SHA256)
        for pairs in self.panels.values():
            groups = report.analyze(pairs)
            self.assertEqual([groups[k]['n'] for k in ('all','AB','BA','warm','first_pair')], [20,10,10,19,1])
            all_rows = groups['all']
            self.assertEqual(all_rows['matched']['input'], dict(equal=20, n=20))
            self.assertEqual(all_rows['matched']['request'], dict(equal=0, n=20))
            self.assertEqual((all_rows['A']['cold'], all_rows['B']['cold']), (1,0))
            self.assertEqual(all_rows['B']['holds'], 0)
            for i, arm in enumerate('AB'):
                stats = all_rows[arm]
                self.assertEqual(stats['requests'], 20)
                self.assertEqual(stats['unused'] + stats['ranked'], 20)
                self.assertEqual(stats['success'] + stats['failed'], 20)
                for event in (report.MOTION, report.PROGRESS):
                    hits = sum(bool(p[i]['success']) and p[i][event] is not None and
                               p[i][event] <= 100.0 for p in pairs)
                    self.assertEqual(all_rows[event+'_and_success'][arm], hits)
                    measured = sorted(p[i][event] for p in pairs if all(r[event] is not None for r in p))
                    timing = all_rows['times'][event]
                    self.assertEqual(timing['n'], len(measured))
                    if len(measured) == 20:
                        self.assertAlmostEqual(timing[arm]['p95'], .95*measured[-2]+.05*measured[-1], places=9)

    def test_missing_observation_is_kept_in_deadline_denominator(self):
        pairs = self.panels['remaining']
        a, b = pairs[0]
        a = dict(a, first_motion_ms=None, no_motion=1, success=0,
                 task_progress_ms=None, no_progress=1)
        b = dict(b, first_motion_ms=100., success=1)
        summary = report.summarize([(a,b)])
        self.assertEqual(summary['n'], 1)
        self.assertEqual(summary['A']['no_motion'], 1)
        self.assertEqual(summary['times'][report.MOTION]['n'], 0)
        self.assertIsNone(summary['times'][report.MOTION]['B']['p95'])
        self.assertEqual(summary[report.MOTION+'_and_success']['gained'], 1)
        self.assertEqual(summary['outcomes']['gained'], 1)

    def test_order_preserves_original_clocks(self):
        for pairs in self.panels.values():
            groups = report.analyze(pairs)
            for label, group in groups.items():
                for clock in (report.MOTION, report.PROGRESS):
                    hits = group[clock + '_and_success']
                    self.assertEqual(hits['B']-hits['A'], hits['gained']-hits['lost'])
                    self.assertEqual(sum(hits[k] for k in ('gained','lost','both','neither')), group['n'])
            for arm in 'AB':
                for key in ('success','no_motion','no_progress','requests','ranked','unused'):
                    self.assertEqual(groups['all'][arm][key],
                                     groups['AB'][arm][key]+groups['BA'][arm][key])
                    self.assertEqual(groups['all'][arm][key],
                                     groups['warm'][arm][key]+groups['first_pair'][arm][key])

    def test_scheduled_tasks(self):
        pairs = self.panels['remaining']
        self.assertIsInstance(pairs, list)
        self.assertEqual({(a['task'],a['episode']) for a,b in pairs},
                         {(t,e) for t in range(6,10) for e in range(8,13)})
        for t, expected in zip(range(6,10), [3,2,3,2]):
            arm = [a for a,b in pairs if a['task']==t]
            self.assertEqual(sum(a['order']==1 for a in arm), expected)
        if all((report.CSV.parent/name).is_file() for name in report.PREVIOUS):
            self.assertEqual(report.coverage(pairs)['pairs'], 50)

    def test_reject_mismatch(self):
        with self.assertRaises(ValueError):
            report.validate(self.rows[:-1])
        for key, val in [('cold',0), ('panel','tasks'), ('arm','B'), ('order',2), ('episode', 13),
                         ('first_motion_ms', float('nan')), ('model_ran', 0), ('gate_pending',1),
                         ('input_sha256','a'*64), ('request_sha256',self.rows[-1]['request_sha256']),
                         ('no_motion',1-self.rows[0]['no_motion']), ('holds',301), ('success',2)]:
            changed = [dict(r) for r in self.rows]
            changed[0][key] = val
            with self.subTest(field=key), self.assertRaises(ValueError):
                report.validate(changed)

if __name__ == '__main__':
    unittest.main()
