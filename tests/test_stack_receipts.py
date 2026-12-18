"""Coverage, failure and timing checks for the development ledger."""
import unittest
from scripts import verify_stack_recovery as receipts


class StackReceipts(unittest.TestCase):
    def test_registered_trials(self):
        stats = receipts.analyze(receipts.read_rows())
        self.assertEqual([stats[m]['solved'] for m in ('consensus', 'memory')], [2, 3])
        self.assertEqual([stats[m]['model_calls'] for m in ('consensus', 'memory')], [9, 6])
        self.assertEqual([stats[m]['solved_and_home'] for m in ('consensus', 'memory')], [0, 0])
        self.assertEqual(stats['memory']['identical_initial_inputs'], 0)

    def test_selected_handoffs_stay_separate(self):
        stats = receipts.analyze(receipts.read_rows())
        self.assertEqual([stats[m]['runs'] for m in ('consensus', 'memory', 'local')], [6, 6, 2])
        self.assertEqual(stats['local']['solved'], 2)
        self.assertEqual(stats['local']['solved_and_home'], 0)
        self.assertEqual(stats['local']['model_calls'], 0)
        self.assertEqual(stats['local']['identical_initial_inputs'], 0)

    def test_no_cross_case_substitution(self):
        rows = receipts.read_rows()
        rows[1]['seed'] += 1
        with self.assertRaisesRegex(ValueError, 'layout'):
            receipts.analyze(rows)

    def test_missing_motion_stays_missing(self):
        rows = receipts.read_rows()
        rows[0]['first_motion_ms'] = None
        self.assertEqual(receipts.analyze(rows)['consensus']['missing_motion'], 1)

    def test_duplicate_or_missing(self):
        rows = receipts.read_rows()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            receipts.analyze(rows[:-1])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            receipts.analyze(rows + rows[:1])
