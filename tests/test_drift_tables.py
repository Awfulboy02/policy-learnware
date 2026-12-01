from itertools import combinations
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from drift_tables import evidence_table, selection_table, trace_tables
from policy_learnware.data import write_json
from policy_learnware.selection_archive import dmc_random4_records, dope_records, scored_record


def trace_panel():
    rows = []
    for episode in (1, 2, 3):
        for policy, reward in (("better", 2.), ("worse", 1.)):
            for mode in "ABC":
                for horizon in (1, 2):
                    truth = horizon * reward
                    score = -truth if mode == "C" and horizon == 2 else truth + 1
                    rows.append(dict(benchmark="DMC", task="Toy", split="development", request="q",
                        reference="original", model="adm-L1", model_seed=None, gamma=1, prefix_steps=0,
                        protocol="deterministic", episode=episode, actual_reset=episode, policy=policy,
                        horizon=horizon, observed_steps=horizon, mode=mode, true_return=truth, pred_return=score))
    return rows


class DriftTablesTest(unittest.TestCase):
    def test_paired_orders(self):
        rows = trace_panel()
        out = trace_tables(rows, 0., 2, 50)
        evidence = out["path_evidence"]
        self.assertFalse(evidence[0]["new_C_reversal"])
        self.assertTrue(evidence[1]["new_C_reversal"])
        self.assertTrue(any(r["first_observed_reversal"] == 2 for r in out["pairs"]))
        rows[-1]["pred_return"] = None
        self.assertEqual(trace_tables(rows, 0., 2, 50)["pairs"][-1]["order"], "unavailable")
        rows[-1]["pred_return"] = 3.
        for r in rows:
            if r["policy"] == "better":
                r["actual_reset"] += 10
        with self.assertRaisesRegex(ValueError, "different starts"):
            trace_tables(rows, 0., 2, 50)

    def test_early_terminal_has_true_return_but_no_full_model_comparison(self):
        rows = trace_panel()
        for r in rows:
            if r["policy"] == "better" and r["horizon"] == 2 and r["episode"] == 1:
                r.update(observed_steps=1, true_termination_step=1)
        report = trace_tables(rows, 0., 1, 50)
        last = report["pairs"][-1]
        self.assertEqual(last["truth"], "separated")
        self.assertFalse(last["full_model_support"])
        self.assertEqual(last["order"], "observed_prefix_only")
        self.assertIsNone(last["first_observed_reversal"])

    def test_dmc_random4_replay_against_enumeration(self):
        values = dict(a=4., b=-1., c=5., d=8., e=2., f=12.)
        estimates = dict(a=3., b=3., c=1., d=-1., e=4., f=None)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            episodes = {}
            for name, value in values.items():
                path = root / f"{name}.npz"
                np.savez(path, rewards=[value])
                episodes[name] = [str(path)]
            write_json(root/"truth.json", {"requests":{"q":episodes}})
            run = dict(task="Toy", request="q", horizon=1, gamma=1., split="development", pool=list(values),
                       method="model-return", retrieval="all", on_invalid="abstain", backbone="adm", span=1,
                       estimates=estimates, episode_indices=[0], reference_episode_indices=[7])
            write_json(root/"ranks/q/adm-L1.json", run)
            row, = dmc_random4_records(root/"ranks", root/"truth.json")
        subsets = list(combinations(values, 4))
        valid = [s for s in subsets if all(estimates[p] is not None for p in s)]
        best = max(values.values())
        oracle = lambda s: max(values[p] for p in s)
        chosen = lambda s: values[min(s, key=lambda p: (-estimates[p], p))]
        self.assertEqual(row["episodes"], [7])
        self.assertEqual((row["subsets"], row["valid_subsets"]), (len(subsets),len(valid)))
        self.assertIsNone(row["seconds"])
        for metric, expected in dict(recall_all_subsets=[best-oracle(s) for s in subsets],
                                     recall=[best-oracle(s) for s in valid],
                                     rerank=[oracle(s)-chosen(s) for s in valid],
                                     regret=[best-chosen(s) for s in valid]).items():
            self.assertAlmostEqual(row[metric], np.mean(expected))

    def test_dope_archive_uses_pool_range_and_keeps_abstentions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "judges/halfcheetah/adm-v2"
            meta = dict(task="HalfCheetah-v2", dope_protocol="adm-v2", horizon=10, gamma=.9)
            write_json(labels/"returns.json", {"a":[1.,1.], "b":[6.,6.], "c":[11.,11.]})
            write_json(labels/"protocol.json", meta)
            score = dict(**meta, full_pool_best=11., panel_size=3, candidates=2, selected=None,
                         status="unavailable", chosen_return=None, recall_loss=5., rerank_loss=None,
                         normalized_regret_at_1=None, finite_estimates=1)
            arm = dict(score=score, run=dict(episode_indices=[0], seconds=dict(request_call=1.), shortlist=["a","b"],
                                             estimates={"a":1.,"b":None}))
            doc = dict(task=meta["task"], split="medium-replay-v2", request="q", seed=0, method="pcm",
                       arms={"rkme-2":arm}, random_expectation={"2":dict(subsets=3, valid=1,
                           mean_chosen_return=1., mean_regret_valid=10., mean_recall_loss=2., mean_rerank_loss_valid=8.)})
            data = json.dumps(doc).encode()
            with tarfile.open(root/"scores.tar.gz","w:gz") as archive:
                for prefix in ("results","extra"):
                    info = tarfile.TarInfo(f"{prefix}/halfcheetah/medium-replay/seed-0/q/pcm.json")
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
            records = list(dope_records(root/"scores.tar.gz", root/"judges"))
            self.assertEqual(len(records),2)
            self.assertEqual(records[0]["recall"],.5)
            self.assertIsNone(records[0]["regret"])
            summary = selection_table(records)["by_task"]
            self.assertEqual(summary[0]["returned_requests"],0)
            self.assertEqual(summary[1]["valid_subset_fraction"],1/3)
            self.assertEqual(summary[1]["regret"],1.)
            self.assertEqual(summary[1]["rerank"],.8)

    def test_changed_reference_uses_same_judge(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = dict(request="q", selected="better", shortlist=["better"], pool=["better","worse"],
                       method="rkme", horizon=2, gamma=1., episode_indices=[0,1])
            setting = dict(task="Toy", split="development", retrieval="rkme", pool_size=2, k=1,
                           method="rkme", horizon=2, gamma=1.)
            score = dict(request="q", selected="better", method="rkme", status="ok", setting=setting,
                         n_estimates=0, n_finite=0, chosen_return=4., recall_loss=0., rerank_loss=0.,
                         total_regret=0.,episode_returns={"better":[3.,5.],"worse":[2.,2.]})
            def archived():
                write_json(root/"run.json",run)
                write_json(root/"score.json",score)
                return selection_table([scored_record(root/"score.json",root/"run.json")])
            original = archived()
            run.update(selected="worse",shortlist=["worse"],episode_indices=[10,11])
            score.update(selected="worse",chosen_return=2.,recall_loss=2.,total_regret=2.)
            changed = archived()
            report = evidence_table(original, {}, changed)["reference_replacement_minus_original"]
            self.assertEqual(report[0]["recall_change"],2.)
            self.assertEqual(report[0]["judge_check"],"paired_episode_returns")
            score["episode_returns"]["better"] = [5.,3.]
            with self.assertRaisesRegex(ValueError, "unequal per-policy"):
                evidence_table(original, {}, archived())
