import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from policy_learnware.data import episode_prefix, load_episode
from policy_learnware.policies import BoundedLaplace
from policy_learnware.probability_benchmark import log_episodes


class BoundedExecutionTest(unittest.TestCase):
    def test_density_and_per_episode_action_streams(self):
        law = BoundedLaplace(lambda x: np.asarray(x), .3, seed=4)
        grid = np.linspace(-1, 1, 4001)[:, None]
        # One-sided truncation at the edge changes the normalizing constant substantially.
        trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        for loc in (-1., .15, 1.):
            density = np.exp(law.log_prob(np.full_like(grid, loc), grid))
            self.assertAlmostEqual(trapezoid(density, grid[:, 0]), 1., places=5)
        obs = np.array([[-1., .1], [.5, 1.]])
        seeds = [5, 91]
        streams = [np.random.default_rng(s) for s in seeds]
        separate = [np.random.default_rng(s) for s in seeds]
        for _ in range(5):
            action, logp = law.sample_with_log_prob(obs, streams)
            np.testing.assert_array_equal(action, np.stack([law.sample(x, r) for x, r in zip(obs, separate)]))
            np.testing.assert_array_equal(logp, law.log_prob(obs, action))
            self.assertTrue(np.all(np.abs(action) <= 1))
        self.assertEqual(law.log_prob([0.], [1.01]), -np.inf)

    def test_behavior_log_prob_follows_collected_action_and_prefix(self):
        obs = np.array([[-.5], [.7]])
        law = BoundedLaplace(lambda x: x, .2, seed=1)
        panel = dict(resets=[1, 2], policy_seeds=[9, 10])
        with TemporaryDirectory() as tmp, patch(
                "policy_learnware.probability_benchmark.target_judge.PairedEnvironment") as make:
            env = make.return_value
            env.actual_seeds = [11, 22]

            def rollout(policy, settings, record):
                streams = [np.random.default_rng(n) for n in settings["policy_seeds"]]
                for t in range(2):
                    a, lp = policy.sample_with_log_prob(obs, streams)
                    record(obs, a, obs, lp)
                return [(np.ones(1), True), (np.ones(2), False)]
            env.rollout.side_effect = rollout
            folder = Path(tmp)/"request"
            first, second = log_episodes(folder, panel, law)
            e = load_episode(folder/second)
            np.testing.assert_array_equal(e.behavior_log_prob, law.log_prob(e.obs, e.actions))
            np.testing.assert_array_equal(episode_prefix(e, 1).behavior_log_prob, e.behavior_log_prob[:1])
            self.assertTrue(e.truncated[-1])
            self.assertTrue(load_episode(folder/first).terminated[-1])
