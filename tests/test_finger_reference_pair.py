"""The replacement reference must see the same four initial states in archive order."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import finger_reference_pair as ref


class Env:
    def __init__(self, panel):
        self.actual_seeds = [s + 1 for s in panel["resets"]]
        self.initial = SimpleNamespace(obs=np.asarray(self.actual_seeds)[:, None])

    def rollout(self, actor, panel, trace=None):
        obs = self.initial.obs
        if trace is not None:
            trace.step(0, np.arange(len(obs)), observations=obs, next_observations=obs, actions=obs*0.,
                       rewards=np.ones(len(obs)), terminated=np.zeros(len(obs), bool), truncated=np.ones(len(obs), bool))
        return [(np.ones(1), False) for _ in obs]


class FingerReferenceTest(unittest.TestCase):
    @patch.object(ref, "PairedEnvironment", Env)
    def test_replacement_and_independent_qualification(self):
        catalog = dict(settings=dict(task="FingerTurnHard", horizon=1), policies={"a": {}})
        grp = dict(task_group="q", query_resets=list(range(5)), query_policy_seeds=list(range(5)),
                   effect_resets=list(range(20,28)), effect_policy_seeds=list(range(8)),
                   environment=dict(reset_sampler={"weights":[.5,.5]}))
        manifest = dict(groups=[grp], task_contract=dict(task="FingerTurnHard", horizon=1, config={}, action_dim=1))
        ranking = dict(request="q", task="FingerTurnHard", pool=["a"], episode_indices=[3,2,4,1])
        quality = ref.qualify(None, ref.request_panel(catalog,manifest,"q"), manifest, 42, 3, 1.)
        self.assertTrue(quality["qualified"])
        self.assertFalse(set(quality["sources"]["s0"]["seeds"]) & set(quality["sources"]["s1"]["seeds"]))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i in range(5):
                p = root / f"old{i}.npz"
                np.savez(p, requested_reset=i, actual_reset=i+1, observations=[[i+1]])
                paths.append(str(p))
            users = {"requests":{"q":{"episodes":paths,"split":"development"}}}
            name, old, new = ref.paired_request(catalog, manifest, users, ranking, None, root)
            self.assertEqual(name, "q")
            self.assertEqual(old["reference_episode_indices"], [3,2,4,1])
            for idx, p in zip(old["reference_episode_indices"], new["episodes"]):
                with np.load(p) as ep:
                    self.assertEqual(int(ep["requested_reset"]), idx)
            np.savez(paths[3], requested_reset=3, actual_reset=4, observations=[[99]])
            with self.assertRaisesRegex(ValueError, "initial state"):
                ref.paired_request(catalog, manifest, users, ranking, None, root)
