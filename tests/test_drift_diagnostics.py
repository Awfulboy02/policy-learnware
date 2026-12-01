"""Analytic check of feedback, time-limit handling and failed diagnostic lanes."""
import unittest

import numpy as np
import torch

from policy_learnware.data import Episode
from policy_learnware.drift_diagnostics import infer_steps, prefix_rows


class BiasedDynamics:
    def reset(self, state):
        return None

    def step(self, state, action, memory):
        return state + action + 1, state[:, 0], torch.ones_like(state[:, 0]), None


class DriftTest(unittest.TestCase):
    def test_paired_prefixes(self):
        # True policy a=s and dynamics s'=s+a double the state on each step.
        obs = np.array([[1.], [2.], [4.]])
        ep = Episode(obs, obs, obs[:, 0], obs * 2, np.zeros(3, bool),
                     np.array([False, False, True]), np.array([True, True, False]))
        pred = infer_steps(BiasedDynamics(), lambda states, t: states, ep,
                           prefix_steps=0, steps=3, device='cpu')
        rows = {(r['mode'], r['horizon']): r for r in prefix_rows(pred, ep, [1, 3, 5], 0, .5)}
        for mode in 'ABC':
            self.assertEqual(rows[mode, 1]['pred_return'], 1)
            self.assertEqual(rows[mode, 3]['true_return'], 3)
            self.assertTrue(rows[mode, 3]['truncated'])
            self.assertIsNone(rows[mode, 3]['true_termination_step'])
            self.assertFalse(rows[mode, 5]['complete_horizon'])
            self.assertEqual(rows[mode, 5]['observed_steps'], 3)
        self.assertEqual(rows['A', 3]['state_count'], 2)
        self.assertEqual(rows['A', 3]['state_rmse_by_dim'], [1.])
        self.assertEqual(rows['B', 3]['action_rmse'], 0)
        self.assertGreater(rows['C', 3]['action_rmse'], 0)
        # True/A rewards [1,2,4], B [1,3,6], C [1,3,7].
        self.assertEqual([rows[m, 3]['pred_return'] for m in 'ABC'], [3., 4., 4.25])
        pred[1, 2, -2] = np.inf
        pred[0, 1, -1] = .5
        ep.terminated[-1], ep.truncated[-1] = True, False
        rows = {r['mode']: r for r in prefix_rows(pred, ep, [3], 0, .5)}
        self.assertEqual(rows['B']['pred_return'], 2.5)
        self.assertEqual(rows['B']['pred_termination_step'], 1)
        self.assertEqual(rows['B']['true_termination_step'], 3)
        self.assertEqual(rows['C']['first_nonfinite_step'], 2)
        self.assertIsNone(rows['C']['pred_return'])
