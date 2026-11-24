import unittest

import numpy as np

from policy_learnware.pilot_transfer import summarize


class TransferReportTest(unittest.TestCase):
    def test_winner_is_selected_without_report_rewards(self):
        # Opposite source specialists on selection resets, reversed on report resets.
        returns = np.array([[[10, 10, 0, 0], [0, 0, 10, 10]],
                            [[0, 0, 10, 10], [10, 10, 0, 0]]])
        rows = summarize(["A", "B"], returns, n_select=2)
        first = rows["requests"][0]
        self.assertEqual(first["selected_on_independent_panel"], "B")
        self.assertEqual(first["uniform_return"], 5)
        self.assertEqual(first["selected_minus_uniform"], -3.75)
        self.assertEqual(first["paired_ci95"], [-3.75, -3.75])
        self.assertEqual(first["report_panel_max_minus_uniform"], 3.75)
        self.assertEqual(rows["equal_request_mean"]["selected_minus_uniform"], -2.5)

    def test_same_fixed_policy_for_all_requests_is_chosen_on_development_panel(self):
        returns = np.array([[[10, 10, 1, 1], [0, 0, 10, 10]],
                            [[6, 6, 2, 2], [8, 8, 10, 10]]])
        rows = summarize(["A", "B"], returns, n_select=2)
        self.assertEqual(rows["best_fixed_policy"], "A")
        self.assertEqual([r["selected_minus_fixed"] for r in rows["requests"]],
                         [8.125, 0., 0., 0.])
        self.assertEqual(rows["equal_request_mean"]["selected_minus_fixed_ci95"],
                         [2.03125, 2.03125])
