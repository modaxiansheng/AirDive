"""Coverage and integrity checks for three RoboDojo batches."""
import copy
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import verify_dojo_extensions as verify
finally:
    sys.path.pop(0)


class ExtensionTest(unittest.TestCase):
    def setUp(self):
        self.base, self.rows = verify.load(os.environ.get('AIRDIVE_DOJO_CHECKPOINT', verify.CHECKPOINT))

    def rejected(self, rows):
        with self.assertRaises(ValueError):
            verify.verify(self.base, rows)

    def test_checkpoint_stays_separate(self):
        snapshot = copy.deepcopy(self.base)
        result = verify.verify(self.base, self.rows)
        self.assertEqual(snapshot, self.base)
        self.assertEqual(result['checkpoint']['valid'], 3924)
        self.assertEqual(result['updated'], dict(planned=6300, valid=3940, success=214, failure=3726,
                                                error=31, pending=2329, complete=7, configurations=54))
        for task, row in result['configurations'].items():
            self.assertEqual(row['valid'], 75)
            self.assertEqual(row['success'], {'stack_blocks': 57, 'stack_blocks_random': 4}.get(task, 0))
            self.assertEqual([row['seed'+str(i)] for i in range(3)], [25]*3)

    def test_model_use_and_first_actions(self):
        report = verify.verify(self.base, self.rows)['panels']
        for name, expected in [('bowls', (5, 20, 15, 12, 0, 0)), ('blocks', (1, 3, 3, 3, 4, 3))]:
            keys = ('model_episodes', 'model_calls', 'model_rejected', 'model_rejected_with_steps',
                    'motion_within_100ms', 'success_within_100ms')
            self.assertEqual(tuple(report[name][k] for k in keys), expected)
        self.assertAlmostEqual(report['bowls']['later_p95_ms'], 1333.9531157165766)
        self.assertAlmostEqual(report['blocks']['later_p95_ms'], 90.05603846162558)
        self.assertTrue(all(not r['model_calls'] for r in self.rows if r['success'] and r['panel'] != 'mixed'))
        self.assertEqual(sum(r['exposure'] == 'same_input' for r in self.rows), 3)

    def test_mixed_panel_counts_motion_only_where_observed(self):
        summary = verify.verify(self.base, self.rows)['panels']['mixed']
        self.assertEqual((summary['episodes'], summary['success'], summary['no_motion']), (7, 1, 3))
        self.assertEqual((summary['plans'], summary['model_calls'], summary['model_rejected'],
                          summary['model_rejected_with_steps']), (28, 26, 25, 10))
        self.assertEqual((summary['later_n'], summary['success_within_100ms']), (3, 0))
        self.assertAlmostEqual(summary['later_p95_ms'], 1018.8561525195837)
        self.assertEqual(sum(r['exposure'] == 'registered' for r in self.rows), 3)
        no_motion = [r for r in self.rows if r['first_motion_ms'] is None]
        self.assertEqual(len(no_motion), 3)
        self.assertIsNone(verify.panel_summary(no_motion)['later_p95_ms'])

    def test_missing_events_require_complete_evidence(self):
        blank = next(i for i, r in enumerate(self.rows) if r['first_motion_ms'] is None)
        for k, v in [('steps', 1), ('first_motion_step', 1), ('first_motion_ms', 0.0),
                     ('displacement_m', 0.002), ('budget', 550)]:
            with self.subTest(field=k):
                changed = copy.deepcopy(self.rows)
                changed[blank][k] = v
                self.rejected(changed)
        for k in verify.MOTION:
            self.rows[0][k] = None
        self.rejected(self.rows)

    def test_incomplete_reordered_or_duplicate(self):
        self.rejected(self.rows[:-1])
        self.rejected(self.rows[::-1])
        self.rows[1]['record_sha256'] = self.rows[0]['record_sha256']
        self.rejected(self.rows)

    def test_distinct_but_already_scored(self):
        # Replacing a missing layout with a prior one preserves the counts per seed.
        self.rows[0]['layout'] = 2
        self.rows[0]['uid'] = verify.uid('stack_bowls', 0, 2)
        with self.assertRaisesRegex(ValueError, 'Prior UID'):
            verify.verify(self.base, self.rows)

    def test_invalid_motion_and_call_evidence(self):
        for col, value in [('first_motion_ms', float('nan')), ('first_motion_step', 0),
                           ('displacement_m', .0009), ('model_tokens', 0), ('success', 1),
                           ('ik_misses', 800), ('model_rejected_with_steps', 4)]:
            with self.subTest(field=col):
                rows = copy.deepcopy(self.rows)
                rows[0][col] = value
                self.rejected(rows)

    def test_digest_and_checkpoint_drift(self):
        with self.assertRaisesRegex(ValueError, 'checksum'):
            verify.read(verify.CSV, 'd'*64)
        self.base[0]['valid'] += 1
        self.rejected(self.rows)


if __name__ == '__main__':
    unittest.main()
