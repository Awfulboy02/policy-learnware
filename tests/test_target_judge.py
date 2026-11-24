from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from policy_learnware.data import read_json, write_json
from policy_learnware.evaluation import score
from policy_learnware.target_judge import _reset_measure, index, request_panel, run


class PairedJudgeTest(unittest.TestCase):
    def test_finger_component_uses_target_height_relative_to_hinge(self):
        env = Mock()
        env.mj_model.body.return_value.mocapid = [1]
        env.mj_model.joint.return_value.id = 2
        measure = _reset_measure("FingerTurnHard", env, {"reset_feature": "target_z_minus_hinge_z_m"})
        state = Namespace(data=Namespace(mocap_pos=np.zeros((2, 3)), xanchor=np.zeros((3, 3))))
        state.data.xanchor[2, 2] = .5
        state.data.mocap_pos[1, 2] = .25
        self.assertEqual(measure(state), -.25)
        state.data.mocap_pos[1, 2] = .75
        self.assertEqual(measure(state), .25)

    def test_shards_and_resume_preserve_paired_truth(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            args = Namespace(catalog=root/"catalog.json", manifest=root/"manifest.json",
                             out=root/"judge", request="dev", requests=["dev"], start=0, stop=1)
            cat = {"settings": {"task": "WalkerWalk", "horizon": 2}, "policies": {
                name: {"policy": {"kind": "frozen_torch", "path": name}} for name in ("a", "b")}}
            group = {"task_group": "dev", "environment": {"reset_sampler": {}},
                     "effect_resets": list(range(8)), "effect_policy_seeds": list(range(20, 28)),
                     "query_resets": [200]}
            manifest = {"groups": [group], "task_contract": dict(cat["settings"], config={}, action_dim=1)}
            write_json(args.catalog, cat)
            write_json(args.manifest, manifest)
            with patch("policy_learnware.target_judge.PairedEnvironment") as make, patch(
                "policy_learnware.target_judge.load_policy", side_effect=lambda spec: spec["path"]
            ):
                sampler = make.return_value
                sampler.actual_seeds = list(range(10, 18))
                sampler.rollout.side_effect = lambda policy, panel: [
                    (np.array([1., float(policy == "a")]), False) for _ in panel["resets"]]
                run(args)
                run(args)
                self.assertEqual(sampler.rollout.call_count, 1)
                with self.assertRaises(FileNotFoundError):
                    index(args)
                args.start, args.stop = 1, 2
                run(args)
            index(args)
            truth = args.out/"truth.json"
            with np.load(read_json(truth)["requests"]["dev"]["b"][3]) as ep:
                self.assertEqual((ep["requested_reset"], ep["actual_reset"], ep["policy_seed"]), (3, 13, 23))
            rank = root/"rank.json"
            write_json(rank, dict(request="dev", pool=["a", "b"], shortlist=["b"], selected="b",
                                  method="rkme", horizon=2, gamma=1, status="ok"))
            self.assertEqual(score(rank, truth)["total_regret"], 1)
            group["effect_resets"][0] = 200
            with self.assertRaisesRegex(ValueError, "share a reset"):
                request_panel(cat, manifest, "dev")
