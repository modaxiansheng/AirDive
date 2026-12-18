"""The combined intervention has matched inputs and can change commands."""
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
try:
    import verify_frame_combined as combined
finally:
    sys.path.pop(0)


class CombinedEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.pairs = combined.load()
        self.summary = combined.analyze(self.pairs)

    def test_distinct_runs_same_starts(self):
        overlap = combined.overlap(self.pairs)
        self.assertEqual(overlap['same_inputs_all_four_runs'], 15)
        self.assertEqual(overlap['same_trace_as_reuse_only_run'], {'A': 15, 'B': 10})
        self.assertEqual([self.summary[s]['n'] for s in ('A_first', 'B_first', 'both_warm')],
                         [8, 7, 14])

    def test_motion_and_whole_episode_clocks(self):
        total = self.summary['all']
        self.assertEqual(total['B_faster'], 12)
        self.assertAlmostEqual(total['A']['first_motion_ms']['p95'], 167.302587, places=5)
        self.assertAlmostEqual(total['B']['first_motion_ms']['p95'], 74.746393, places=5)
        delta = 'paired_median_B_minus_A'
        self.assertAlmostEqual(total[delta]['first_motion_ms'], -85.031712, places=5)
        self.assertAlmostEqual(total[delta]['full_s'], -.057612225, places=7)
        self.assertLess(self.summary['A_first'][delta]['full_s'], 0)
        self.assertGreater(self.summary['B_first'][delta]['full_s'], 0)

    def test_request_is_distinct_from_ranking(self):
        a, b = (self.summary['all'][side] for side in 'AB')
        self.assertEqual((a['model_ran'], b['model_ran']), (15, 15))
        self.assertEqual((a['ranked'], b['ranked']), (5, 0))
        self.assertEqual((a['holds'], b['holds']), (10, 0))
        self.assertEqual((a['gate_pending'], b['gate_pending']), (0, 5))
        self.assertEqual(self.summary['goal_3']['B']['preview_consumed'], 5)
        self.assertEqual(self.summary['goal_5']['B']['gate_pending'], 5)

    def test_first_target_does_not_prove_command_equality(self):
        same = self.summary['all']['matched']
        self.assertEqual((same['input'], same['scores'], same['first_target']), (15, 15, 15))
        for field in ('commands', 'trace', 'nonhold', 'first_task', 'feedback', 'nonhold_feedback'):
            self.assertEqual(same[field], 10)
            self.assertEqual(self.summary['goal_5']['matched'][field], 0)
        self.assertEqual(same['program'], 11)

    def test_deadline_includes_failures(self):
        total = self.summary['all']
        self.assertEqual([total[s]['success'] for s in 'AB'], [14, 14])
        self.assertEqual(total['B']['motion_within_100'], 15)
        for field in (combined.base.MOTION, combined.base.PROGRESS):
            self.assertEqual(total[field + '_and_success']['100'],
                             {'A': 5, 'B': 14, 'gained': 9, 'lost': 0})
        self.assertEqual([self.summary[f'goal_{t}']['first_motion_ms_and_success']['100']['gained']
                          for t in combined.base.TASKS], [0, 5, 4])

    def test_evidence_rejections(self):
        previous = combined.base.load()
        rows = [r for pair in self.pairs for r in sorted(pair, key=lambda r: r['order'])]
        with self.assertRaises(ValueError):
            combined.pair_rows(rows[:-1], previous)
        for field, value in [('input_sha256', '3'*64), ('cold', 0), ('model_ran', 0),
                             ('commands_sha256', 'a'*64), ('request_ms', 0),
                             ('first_motion_ms', float('nan')), ('ranked', 1),
                             ('preview_consumed', 1), ('order', 2), ('success', 0)]:
            altered = [dict(r) for r in rows]
            altered[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                combined.pair_rows(altered, previous)

    def test_svg_rebuild(self):
        svg = combined.render_svg(self.pairs)
        self.assertEqual(svg, combined.SVG.read_text(encoding='utf-8'))
        root = ET.fromstring(svg)
        self.assertEqual(len(root.findall('.//{*}g[@data-start]')), 15)
        self.assertEqual(len(root.findall('.//{*}line[@stroke-dasharray]')), 1)
        for value in ('DEVELOPMENT SAMPLE', 'ready-only ranking', '167.30', '74.75',
                      '100 ms', 'Commands matched in 10/15 pairs', '-57.6 ms'):
            self.assertIn(value, svg)


if __name__ == '__main__':
    unittest.main()
