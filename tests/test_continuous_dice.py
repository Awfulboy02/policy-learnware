import unittest

import numpy as np
import torch

from policy_learnware.continuous_dice import estimate_dice
from policy_learnware.data import Episode


class TriangularPolicy:
    def sample(self, obs, rng):
        return np.sqrt(rng.random((len(obs), 1)))


class ConstantPolicy:
    def __call__(self, obs):
        return np.full((len(obs), 1), 0.25)


def episode(actions, rewards):
    n = len(rewards)
    s = np.zeros((n, 1), dtype=np.float32)
    return Episode(s, np.asarray(actions).reshape(n, 1), np.asarray(rewards), s.copy(),
                   np.arange(n) == n - 1, np.zeros(n, dtype=bool))


class TestContinuousDice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_off_policy_action_shift(self):
        # Uniform logging quadrature, target density 2a on [0,1], r=a.
        rows = [episode([a], [a]) for a in (np.arange(128) + 0.5) / 128]
        for method in ('finite_dualdice', 'finite_bestdice'):
            result = estimate_dice(rows, TriangularPolicy(), method=method, horizon=1,
                                   gamma=1, steps=800, seed=12, device='cpu')
            self.assertAlmostEqual(result['value'], 2 / 3, delta=0.08)
            self.assertAlmostEqual(result['diagnostics']['weight_mass'], 1., delta=0.12)

    def test_absorbing_tail_and_value_units(self):
        # Equal initial mass on one- and two-step episodes: J = 1 + gamma/2.
        rows = [episode([.25] * h, [1.] * h) for h in [1, 2] for _ in range(64)]
        for method in ('dualdice', 'bestdice', 'finite_dualdice', 'finite_bestdice'):
            finite = method.startswith("finite_")
            gamma = 1. if finite else .5
            result = estimate_dice(rows, ConstantPolicy(), method=method, horizon=3,
                                   gamma=gamma, steps=800, seed=12, device='cpu',
                                   validation_episodes=[rows[0], rows[-1]])
            self.assertAlmostEqual(result['value'], 1. + gamma / 2, delta=0.08)
            norm = 1 / 3 if finite else 1 - gamma
            self.assertAlmostEqual(result['diagnostics']['normalized_reward'], norm * result['value'])
            self.assertEqual(result['diagnostics']['holdout_episodes'], 2)
            self.assertTrue(np.isfinite(result['diagnostics']['holdout_moment_residual']))
        wrong = estimate_dice(rows, ConstantPolicy(), method='dualdice', horizon=3, gamma=1.,
                              steps=1, seed=0, device='cpu')
        self.assertEqual(wrong['status'], 'unavailable')
