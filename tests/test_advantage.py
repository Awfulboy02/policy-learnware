import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from policy_learnware.advantage import fit_projection, paired_gap, projected_gap, rollout_return
from policy_learnware.data import Episode
from policy_learnware.rkme import Specification


def trajectory(actions):
    actions = np.array(actions, dtype=np.float32).reshape(-1, 1)
    nxt = actions.cumsum(axis=0)
    obs = nxt - actions
    done = np.zeros(len(obs), dtype=bool)
    return Episode(obs, actions, obs[:, 0], nxt, done, done)


class Accumulator(torch.nn.Module):
    def reset(self, states):
        return None

    def step(self, states, actions, memory):
        reward = states[:, 0]
        return states + actions, reward, torch.ones_like(reward), memory


class Immediate(Accumulator):
    def step(self, states, actions, memory):
        reward = actions[:, 0]
        return states, reward, torch.ones_like(reward), memory


class TestAdvantage(unittest.TestCase):
    def test_gap_uses_remaining_horizon(self):
        # Under s'=s+a, r=s, the expert return is 0+0.5*1+0.25*2 = 1.
        # A neutral frozen candidate receives zero; its probe labels are 0.75,0.5,0.
        model, ep = Accumulator(), trajectory([1, 1, 1])
        self.assertEqual(paired_gap(model, np.zeros_like, [ep], 3, .5), 1.)
        self.assertEqual(paired_gap(model, np.ones_like, [ep], 3, .5), 0.)
        diagnostics = {}
        self.assertEqual(rollout_return(model, np.ones_like, [ep], 3, .5,
                                        diagnostics=diagnostics, reward_bounds=(0, 1)), 1.)
        self.assertEqual(diagnostics, {"first_nonfinite_step": None, "first_reward_oob_step": 3})

    def test_projected_signed_gap(self):
        spec = lambda a: Specification(np.array([[0., a]]), np.ones(1), 1.)
        basis = Specification(np.array([[0., .1], [0., .9]]), np.array([.5, .5]), 1.)
        projection = fit_projection(Immediate(), np.zeros_like, [trajectory([0]), trajectory([1])],
                                    basis, np.zeros(2), np.ones(2), 1, ridge=1e-9)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "g.npz"
            projection.save(p)
            restored = Specification.load(p)
        np.testing.assert_array_equal(restored.points, basis.points)
        self.assertAlmostEqual(projected_gap(restored, spec(1), spec(0), 1), 1., places=6)
        self.assertAlmostEqual(projected_gap(restored, spec(0), spec(1), 1), -1., places=6)
