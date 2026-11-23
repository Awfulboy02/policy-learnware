import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from policy_learnware.continuous_ratio import _mrdr_rows, _mrdr_terms, estimate_ratios
from policy_learnware.ope import fit_fqe_critic


class Uniform:
    def sample(self, obs, rng):
        return rng.uniform(-1, 1, (len(obs), 1))

    def log_prob(self, obs, actions):
        return np.full(len(obs), -np.log(2.))


class Tilted(Uniform):
    def sample(self, obs, rng):
        return 2 * np.sqrt(rng.random((len(obs), 1))) - 1

    def log_prob(self, obs, actions):
        return np.log1p(actions[:, 0]) - np.log(2.)


def episode(a):
    return SimpleNamespace(obs=np.zeros((1, 1)), next_obs=np.zeros((1, 1)),
                           actions=np.array([[a]]), rewards=np.array([a]),
                           terminated=np.array([True]), next_valid=None,
                           behavior_log_prob=np.array([-np.log(2.)]))


class ContinuousRatios(unittest.TestCase):
    def test_known_continuous_return_and_shared_critic(self):
        # Two-node Gaussian quadrature integrates pi(a)*a exactly.
        eps = [episode(-1/np.sqrt(3)), episode(1/np.sqrt(3))]
        methods = ["is", "wis", "pdis", "wpdis", "dr", "wdr", "mrdr"]
        with patch("policy_learnware.continuous_ratio.fit_fqe_critic", wraps=fit_fqe_critic) as fit:
            result = estimate_ratios(eps, Tilted(), methods=methods, horizon=1, gamma=1.,
                                     steps=4, behavior=Uniform())
            self.assertEqual(fit.call_count, 2)
        for name, row in result.items():
            self.assertEqual(row["status"], "ok", (name, row))
            if name in methods[:4]:
                self.assertAlmostEqual(row["value"], 1/3, places=6)
        eps[0].behavior_log_prob = None
        self.assertIn("missing", estimate_ratios(eps, Tilted(), methods=["is"], horizon=1,
                                                  gamma=1.)["is"]["reason"])

    def test_raw_weight_underflow_is_reported(self):
        eps = [episode(1.), episode(1.)]
        class RareAction(Uniform):
            def log_prob(self, obs, actions):
                return np.full(len(obs), -1000.)

        reports = estimate_ratios(eps, RareAction(), methods=["is", "wis"], horizon=1, gamma=1.)
        self.assertTrue(reports["is"]["all_final_weights_zero"])
        self.assertEqual(reports["is"]["terminal_weights_underflowed"], 2)
        self.assertAlmostEqual(reports["wis"]["value"], 1.)

    def test_mrdr_gradient_matches_equation_15(self):
        # Enumerate both independent draws for the integral-based sample variance.
        beta = torch.tensor([.7, .3], dtype=torch.float64)
        pi = torch.tensor([.4, .6], dtype=torch.float64)
        q = torch.tensor([-.4, .9], dtype=torch.float64, requires_grad=True)
        ret = torch.tensor(2.)
        weighted = pi / beta * q
        expected = sum(beta[i] * beta[j] * _mrdr_terms(weighted[[i,j]][None,:], weighted[1], ret)
                       for i in range(2) for j in range(2))
        residual = pi * q - torch.tensor([0., ret])
        exact = (residual.square() / beta).sum() - residual.sum().square()
        torch.testing.assert_close(torch.autograd.grad(expected.sum(), q)[0],
                                   torch.autograd.grad(exact, q)[0])
        tails, factors = _mrdr_rows([(np.log([2., .5]), np.array([3., 4.]))], gamma=.8)
        np.testing.assert_allclose(tails, [3 + .8 * .5 * 4, 4])
        np.testing.assert_allclose(factors, [1, .8**2])

if __name__ == "__main__":
    unittest.main()
