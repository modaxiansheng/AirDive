import unittest
from unittest.mock import patch

from scripts import twin_row_guard as guard
from scripts.box_consensus import complete


class RecoveryTests(unittest.TestCase):
    def test_existing_box_wins(self):
        self.assertEqual(complete([1, 1, 5, 5], []), ([1, 1, 5, 5], "primary"))

    def test_one_crop_is_insufficient(self):
        self.assertEqual(complete(None, [([1, 1, 6, 6], 0.98), None]), (None, "insufficient"))

    def test_two_views_agree(self):
        votes = [([1, 1, 7, 7], 0.6), ([2, 1, 8, 7], 0.8)]
        self.assertEqual(complete(None, votes), ([2, 1, 8, 7], "filled"))

    def test_two_groups_abstain(self):
        votes = [([1, 1, 7, 7], 0.6), ([2, 1, 8, 7], 0.8)]
        votes += [([9, 9, 12, 12], 0.9)] * 2
        self.assertEqual(complete(None, votes), (None, "ambiguous"))

    def test_original_layout_has_priority(self):
        with patch.object(guard, "_original_layout", return_value=[1, 2, 3]), \
                patch.object(guard, "_shared_layout") as fallback:
            self.assertEqual(guard._row_layout(None, None), [1, 2, 3])
            fallback.assert_not_called()

    def test_recover_only_on_initial_plan(self):
        with patch.object(guard, "_original_layout", side_effect=guard.PlanningError("no clear row")), \
                patch.object(guard, "_shared_layout", return_value=[1, 2, 3]) as fallback:
            self.assertEqual(guard._row_layout(None, None, first=True), [1, 2, 3])
            with self.assertRaises(guard.PlanningError):
                guard._row_layout(None, None, first=False)
            fallback.assert_called_once()

    def test_do_not_suppress_unrelated_errors(self):
        with patch.object(guard, "_original_layout", side_effect=guard.PlanningError("other")), \
                patch.object(guard, "_shared_layout") as fallback:
            with self.assertRaises(guard.PlanningError):
                guard._row_layout(None, None)
            fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
