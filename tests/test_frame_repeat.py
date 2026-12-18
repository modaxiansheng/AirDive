"""The second host repeats the acquisition order but renders its own frames."""
import unittest
from scripts import verify_frame_repeat as repeat


class FrameRepeatTests(unittest.TestCase):
    def test_counts_and_plot(self):
        pairs = repeat.load()
        stats = repeat.combined.analyze(pairs)
        all_pairs = stats['all']
        self.assertEqual([all_pairs[a]['success'] for a in 'AB'], [14, 14])
        self.assertEqual([all_pairs[a]['ranked'] for a in 'AB'], [5, 0])
        self.assertEqual([all_pairs[a]['model_ran'] for a in 'AB'], [15, 15])
        self.assertEqual(all_pairs['first_motion_ms_and_success']['100'],
                         dict(A=5, B=14, gained=9, lost=0))
        self.assertEqual([round(all_pairs[a]['first_motion_ms']['p95'], 2) for a in 'AB'],
                         [189.31, 85.56])
        self.assertEqual(stats['both_warm']['n'], 14)
        self.assertEqual(repeat.chart(pairs), repeat.SVG.read_text(encoding='utf-8'))

    def test_repeat_is_not_the_reference(self):
        original = repeat.combined.load()
        rows = [r for pair in original for r in sorted(pair, key=lambda r: r['order'])]
        with self.assertRaisesRegex(ValueError, 'overlap'):
            repeat.check(rows, original)

    def test_mismatched_input_within_repeat(self):
        rows = repeat.combined.read_rows(repeat.CSV, repeat.SHA256)
        rows[1]['input_sha256'] = rows[2]['input_sha256']
        with self.assertRaisesRegex(ValueError, 'Different inputs'):
            repeat.check(rows, repeat.combined.load())

    def test_duplicated_input(self):
        rows = repeat.combined.read_rows(repeat.CSV, repeat.SHA256)
        for r in rows[:2]:
            r['input_sha256'] = rows[2]['input_sha256']
        with self.assertRaisesRegex(ValueError, 'Duplicate repeat input'):
            repeat.check(rows, repeat.combined.load())
