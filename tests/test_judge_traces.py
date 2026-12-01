from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import runpy

import numpy as np

from policy_learnware.data import load_episode
from policy_learnware.dope import DopePolicy
from policy_learnware.judge_traces import JudgeTrace
from policy_learnware.target_judge import PairedEnvironment


class JudgeTraceTest(unittest.TestCase):
    def test_deterministic_judge_retains_only_its_actual_steps(self):
        env = PairedEnvironment.__new__(PairedEnvironment)
        env.initial = SimpleNamespace(obs=np.array([[0.], [2.]]))

        def step(state, actions):
            obs = state.obs + actions
            return SimpleNamespace(obs=obs, reward=obs[:, 0], info={}, done=obs[:, 0] >= 3.)

        env.step = step
        panel = dict(resets=[17, 18], horizon=2, action_dim=1)
        trace = JudgeTrace(2, 2)
        episodes = env.rollout(np.ones_like, panel, trace=trace)
        with TemporaryDirectory() as tmp:
            trace.publish(tmp, "actor", [dict(requested_reset=i) for i in panel["resets"]])
            for i, (reward, terminal) in enumerate(episodes):
                path = Path(tmp)/"actor"/f"episode_{i}.npz"
                ep = load_episode(path)
                np.testing.assert_array_equal(ep.rewards, reward)
                np.testing.assert_array_equal(ep.next_obs, ep.obs + ep.actions)
                self.assertEqual(bool(ep.terminated[-1]), terminal)
                self.assertEqual(bool(ep.truncated[-1]), not terminal)
                with np.load(path) as raw:
                    self.assertEqual((raw["candidate"], raw["requested_reset"]), ("actor", 17 + i))
            self.assertEqual(trace.lengths.tolist(), [2, 1])

    def test_dope_google_keeps_old_batch_noise_after_early_termination(self):
        rollout = runpy.run_path(str(Path(__file__).parents[1]/"scripts"/"dope_judge.py"))["rollout"]

        class Env:
            def seed(self, seed):
                self.length = seed

            def reset(self):
                self.t = 0
                return [0.]

            def step(self, action):
                self.t += 1
                return [self.t], float(action[0]), self.t >= self.length, {}

        def actor():
            policy = DopePolicy.__new__(DopePolicy)
            policy.rng = np.random.default_rng([79521, 2])
            policy.action_mode = "google"
            policy.action_dim = 1
            policy.actor = SimpleNamespace(run=lambda _, feeds: [np.tanh(feeds["noise"] + feeds["observations"])])
            return policy

        with patch.dict(rollout.__globals__, HORIZON=3):
            envs, seeds = [Env(), Env()], [1, 5]
            trace = JudgeTrace(2, 3)
            expected, _ = rollout(envs, seeds, actor())
            actual, lengths = rollout(envs, seeds, actor(), trace)
        self.assertEqual(lengths, [1, 3])
        np.testing.assert_array_equal(actual, expected)
        for i, n in enumerate(lengths):
            fields = {key: arr[i, :n] for key, arr in trace.fields.items()}
            replay = actor().act_with_noise(fields["observations"], fields["action_noise"])
            np.testing.assert_array_equal(replay, fields["actions"])
            self.assertEqual((fields["terminated"][-1], fields["truncated"][-1]), (i == 0, i == 1))
