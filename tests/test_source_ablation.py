"""Exercise the uploader, offline recipient and independent judge through the CLI."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from policy_learnware.cli import main
from policy_learnware.data import read_json


class SourceAblationTest(unittest.TestCase):
    def test_published_models_fixed_shortlist_and_signed_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def cli(*args):
                main([str(arg) for arg in args])

            cli("prepare", "ringtrack", "--out", root)
            catalog = root / "catalog" / "catalog.json"
            source = root / "source.json"
            cli("specify", "--source", source, "--settings", root / "settings.json",
                "--out", catalog.parent, "--size", 4, "--iterations", 1)
            rank = ("rank", "--catalog", catalog, "--requests", root / "requests.json",
                    "--request", "left", "--k", 2, "--budget", 1)
            frozen = root / "top.json"
            cli(*rank, "--method", "rkme", "--episode-seed", 0, "--out", frozen)
            reference = read_json(frozen)

            replay = root / "repeat.json"
            cli("rank", "--catalog", catalog, "--requests", root / "requests.json",
                "--request", "left", "--k", 2, "--method", "rkme", "--seed", 42,
                "--replay-ranking", frozen, "--out", replay)
            self.assertEqual(read_json(replay)["episode_indices"], reference["episode_indices"])

            models = ("pam", "pcm", "adm", "adm-v2")
            train = ("--catalog", catalog, "--source", source)
            for method in models:
                cli("fit-dynamics", *train, "--backbone", method, "--steps", 2,
                    "--span", 2 if method.startswith("adm") else 1, "--out", root / method)
            projections = root / "projections"
            cli("fit-projections", *train, "--dynamics", root / "pam", "--samples", 10,
                "--out", projections)

            # After publication the recipient can no longer open private source
            # trajectories or independent judge episodes at the indexed paths.
            for row in read_json(source)["policies"].values():
                for path in row["episodes"]:
                    Path(path).unlink()
            source.unlink()
            sealed = root / "sealed"
            sealed.mkdir()
            episodes = root / "ring_episodes"
            for path in episodes.glob("judge-*.npz"):
                path.rename(sealed / path.name)
            cases = [("am", ()), ("fqe", ()), ("paired-gap", ("--dynamics", root / "pam")),
                     ("projected-gap", ("--projections", projections))]
            cases += [("model-return", ("--dynamics", root / name)) for name in models]
            results = []
            for i, (method, extra) in enumerate(cases):
                out = root / f"rank-{i}.json"
                cli(*rank, "--replay-ranking", frozen, "--episode-seed", 3,
                    "--steps", 2, "--probes", 2, "--method", method, *extra, "--out", out)
                run = read_json(out)
                self.assertEqual(run["status"], "ok", (method, run.get("candidates")))
                self.assertEqual(run["shortlist"], reference["shortlist"])
                self.assertEqual(run["distances"], {})
                self.assertNotEqual(run["episode_indices"], reference["episode_indices"])
                values = run["estimates"]
                lower = method in ("paired-gap", "projected-gap")
                self.assertEqual(run["selected"], sorted(values, key=lambda name:
                                 (values[name] if lower else -values[name], name))[0])
                results.append((out, run, lower))

            for path in sealed.iterdir():
                path.rename(episodes / path.name)
            for out, run, lower in results:
                path = root / "score.json"
                cli("score", "--ranking", out, "--truth", root / "truth.json", "--out", path)
                score = read_json(path)
                true = score["mean_returns"]
                self.assertAlmostEqual(score["rerank_loss"] + score["recall_loss"], score["total_regret"])
                expected = [abs(est - (true["__expert__"] - true[k] if lower else true[k]))
                            for k, est in run["estimates"].items()]
                self.assertAlmostEqual(score["finite_mae"], np.mean(expected))
