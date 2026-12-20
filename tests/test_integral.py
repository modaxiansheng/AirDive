"""Reproduce TR Table 6 and check an independent discrete integral."""
import itertools
import math
import unittest

from scripts.paired_deadlines import Trial, integral, libero, robodojo


class IntegralTests(unittest.TestCase):
    def test_exact_against_each_microsecond(self):
        # The right edge of each unit interval gives its strict-deadline count.
        outcomes = [Trial(t, s) for t, s in itertools.product((0, 2, 4, 6, math.inf), (True, False))]
        for a, b in itertools.product(outcomes, repeat=2):
            shared = entry = exit_ = net = 0
            for deadline in (1, 2, 3, 4):
                x, y = a.time < deadline, b.time < deadline
                shared += (x and y) * (b.passed - a.passed)
                entry += not x and y and b.passed
                exit_ += x and not y and a.passed
                net += (y and b.passed) - (x and a.passed)
            self.assertEqual(integral([a], [b], 4)["totals_us"],
                             dict(shared=shared, entries=entry, exits=exit_, net=net))

    def test_table_6(self):
        areas = robodojo()["integral_by_horizon_s"]
        expected = [
            ("5", "A_to_B", 2, (117.41, 45.88, 2.48, 160.81)),
            ("2", "B_to_P", -2, (-22.34, 4.21, 4.92, -23.05)),
            ("3", "B_to_P", 1, (-21.63, 6.22, 10.04, -25.45)),
            ("4", "B_to_P", 4, (2.11, 12.68, 16.04, -1.25)),
            ("5", "B_to_P", 3, (57.66, 12.78, 20.99, 49.45)),
        ]
        for horizon, pair, delta, cells in expected:
            area = areas[horizon][pair]
            self.assertEqual(area["endpoint_delta"], delta)
            self.assertTrue(all(type(x) is int for x in area["totals_us"].values()))
            self.assertEqual(tuple(round(area["ms_per_input"][key], 2)
                                   for key in ("shared", "entries", "exits", "net")), cells)

    def test_replay_clearance(self):
        result = libero()
        data = result["replay_100_ms"]
        gap = (result["motion"]["joint_by_100_ms"]["second_joint"]
               - result["progress"]["joint_by_100_ms"]["second_joint"])
        self.assertEqual(data["motion_and_success_without_timely_progress"], gap)
        self.assertEqual(gap, 641)
        self.assertEqual(data["of_these_with_view_clearing"], 635)
        self.assertEqual(data["by_clear_steps"], {0: 6, 6: 496, 20: 139})
