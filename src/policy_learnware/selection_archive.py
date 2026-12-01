"""Read v0.2 judge scores. All losses in a row use the same return units."""
from functools import lru_cache
import json
from math import comb
from pathlib import Path
import tarfile

import numpy as np

from .data import read_json
from .evaluation import read_episode_returns


def dmc_entry(score, model, arm, shortlist, episodes):
    cfg = score["setting"]
    return dict(benchmark="DMC", task=cfg["task"], split=cfg["split"], protocol="deterministic",
                request=score["request"], seed=None, episodes=episodes, model=model, arm=arm,
                shortlist=shortlist, k=cfg["k"], pool_size=cfg["pool_size"], gamma=cfg["gamma"],
                horizon=cfg["horizon"], units="raw", status=score["status"], selected=score["selected"],
                chosen_return=score["chosen_return"], recall=score["recall_loss"], rerank=score["rerank_loss"],
                regret=score["total_regret"], seconds=score.get("request_seconds"),
                nonfinite=score["n_estimates"] - score["n_finite"], oob=score.get("finite_oob_returns"))


def dmc_records(full, ablation):
    for path in sorted(full.glob("*/*/*.json")) if full else ():
        doc = read_json(path)
        for key, arm in (("live_top4", "rkme-4"), ("full", "all")):
            shortlist = doc["shortlist"] if arm == "rkme-4" else None
            yield dmc_entry(doc[key], doc["model"], arm, shortlist, doc["episode_indices"])
    for path in sorted(ablation.glob("*/requests/*/*.json")) if ablation else ():
        doc = read_json(path)
        cfg = doc["setting"]
        if cfg.get("backbone"):
            # This switchboard covers the frozen model-return rerankers tested against full.
            if not path.stem.endswith("_model-return_e0_s32") or full:
                continue
            model = path.stem.split("_")[0]
        else:
            model = doc["method"]
        arm = cfg["retrieval"]
        if model == "rkme":
            arm = "raw"
        elif arm != "all":
            arm += f"-{cfg['k']}"
        yield dmc_entry(doc, model, arm, doc["shortlist"], doc["episode_indices"])


def scored_record(score_path, ranking_path):
    """A new DMC ranking scored against evaluation.score's per-episode judge returns."""
    score, run = read_json(score_path), read_json(ranking_path)
    cfg = score["setting"]
    if (score["request"], score["selected"], cfg["method"], cfg["horizon"], cfg["gamma"]) != (
            run["request"], run["selected"], run["method"], run["horizon"], run["gamma"]):
        raise ValueError("ranking and score describe different selections")
    if len(run["shortlist"]) != cfg["k"] or len(run["pool"]) != cfg["pool_size"]:
        raise ValueError("ranking and score disagree on candidate count")
    returns = score["episode_returns"]
    if set(returns) - {"__expert__"} != set(run["pool"]):
        raise ValueError("ranking and scored judge do not use the same pool")
    judge = {p: returns[p] for p in run["pool"]}
    values = {p: float(np.mean(v)) for p, v in judge.items()}
    best = max(values.values())
    if not np.isclose(best - max(values[p] for p in run["shortlist"]), score["recall_loss"]):
        raise ValueError("ranking shortlist and archived recall loss disagree")
    model = f"{cfg['backbone']}-L{cfg['span']}" if cfg.get("backbone") else cfg["method"]
    arm = cfg["retrieval"]
    if cfg["method"] == "rkme":
        arm = "raw"
    elif arm != "all":
        arm += f"-{cfg['k']}"
    row = dmc_entry(score, model, arm, run["shortlist"], run.get("reference_episode_indices") or run["episode_indices"])
    return row | dict(judge=judge, full_pool_best=best)


def random_subset_metrics(values, estimates, k):
    """Exact uniform k-subset expectations, with abstention on any nonfinite estimate."""
    # A candidate at position i in a best-first order wins when all k-1 others
    # are drawn from lower positions. Break estimate ties by ID as in pipeline.rank.
    def expected_winner(order):
        n = len(order)
        weighted = sum(values[name] * comb(n - i - 1, k - 1)
                       for i, name in enumerate(order[:n-k+1]))
        return weighted / comb(n, k)

    if not 1 <= k <= len(values) or set(values) != set(estimates):
        raise ValueError("expected a full pool with matching estimates and judge labels")
    truth_order = sorted(values, key=lambda name: (-values[name], name))
    finite = [name for name in truth_order if estimates[name] is not None and np.isfinite(estimates[name])]
    best = values[truth_order[0]]
    valid_subsets = comb(len(finite), k)
    row = dict(subsets=comb(len(values), k), valid_subsets=valid_subsets,
               recall_all_subsets=best-expected_winner(truth_order),
               chosen_return=None, recall=None, rerank=None, regret=None)
    if valid_subsets:
        chosen = expected_winner(sorted(finite, key=lambda name: (-estimates[name], name)))
        oracle = expected_winner(finite)
        row.update(chosen_return=chosen, recall=best-oracle, rerank=oracle-chosen, regret=best-chosen)
    return row


def dmc_random4_records(rank_dir, truth):
    """Replay the archived full-pool frozen scores for a request; no request-time measurement."""
    for folder in sorted(rank_dir.iterdir()):
        if not folder.is_dir():
            continue
        panel = None
        for path in sorted(folder.glob("*.json")):
            run = read_json(path)
            if run["retrieval"] != "all" or run["method"] != "model-return" or run["on_invalid"] != "abstain":
                raise ValueError(f"{path}: expected archived full-pool model-return with abstention")
            key = (run["task"], run["request"], run["horizon"], run["gamma"], tuple(sorted(run["pool"])))
            if panel is None:
                returns = read_episode_returns(run, truth)
                values = {name: float(np.mean(returns[name])) for name in run["pool"]}
                panel = key
            elif panel != key:
                raise ValueError(f"{folder}: mismatched full rankings for one judge panel")
            metrics = random_subset_metrics(values, run["estimates"], 4)
            yield dict(benchmark="DMC", task=run["task"], split=run["split"], protocol="deterministic",
                       request=run["request"], seed=None, episodes=run.get("reference_episode_indices") or run["episode_indices"],
                       model=f"{run['backbone']}-L{run['span']}", arm="random-expectation-4", k=4,
                       pool_size=len(values), horizon=run["horizon"], gamma=run["gamma"], units="raw",
                       shortlist=None, selected=None, status="expectation", seconds=None, nonfinite=None,
                       oob=None, source="archived_full_scores", **metrics)


def dope_docs(path):
    if path.is_file():
        # Stream members in place. The separate 'extra' stochastic protocol is a different panel.
        with tarfile.open(path, "r|*") as archive:
            for member in archive:
                if member.isfile() and member.name.removeprefix("./").startswith("results/") and member.name.endswith(".json"):
                    yield json.load(archive.extractfile(member))
    else:
        root = path / "results" if (path / "results").is_dir() else path
        for name in sorted(root.glob("*/*/seed-*/*/*.json")):
            yield read_json(name)


@lru_cache(maxsize=32)
def judge_scale(directory, task, protocol):
    root = directory / task.lower().removesuffix("-v2") / protocol
    returns = read_json(root / "returns.json")
    meta = read_json(root / "protocol.json")
    if meta["task"] != task or meta.get("dope_protocol", "google") != protocol:
        raise ValueError(f"wrong task or action protocol in {root}")
    values = [np.mean(v) for v in returns.values()]
    return float(max(values)), float(np.ptp(values)), len(values), meta["horizon"], meta["gamma"]


def dope_records(path, judges):
    for doc in dope_docs(path):
        base = {k: doc[k] for k in ("task", "split", "request", "seed")}
        for arm, payload in doc["arms"].items():
            run, score = payload["run"], payload["score"]
            best, span, panel, h, gamma = judge_scale(judges, base["task"], score["dope_protocol"])
            if (not np.isclose(best, score["full_pool_best"]) or panel != score["panel_size"]
                    or (h, gamma) != (score["horizon"], score["gamma"])):
                raise ValueError(f"score and supplied judge disagree: {base}")
            if span <= 0:
                raise ValueError("DOPE normalized regret requires a positive pool return range")
            timing = run["seconds"]
            common = dict(benchmark="DOPE", **base, model=doc["method"], protocol=score["dope_protocol"],
                          units="pool_range", scale=span, horizon=h, gamma=gamma, pool_size=panel,
                          episodes=run.get("reference_episode_indices", run["episode_indices"]))
            yield dict(**common, arm=arm, k=score["candidates"], shortlist=run["shortlist"],
                       selected=score["selected"], status=score["status"], chosen_return=score["chosen_return"],
                       recall=score["recall_loss"]/span, rerank=None if score["rerank_loss"] is None else score["rerank_loss"]/span,
                       regret=score["normalized_regret_at_1"], seconds=timing.get("request_call", timing.get("total")),
                       nonfinite=len(run["estimates"])-score["finite_estimates"] if arm != "raw" else None, oob=None)
        for k, expected in doc.get("random_expectation", {}).items():
            # Exact expectations over admissible subsets, not another sampled request. Recall
            # uses *all* subsets; the conditional recall is recoverable by the decomposition.
            total = expected["mean_regret_valid"]
            rerank = expected["mean_rerank_loss_valid"]
            yield dict(**common, arm=f"random-expectation-{k}", k=int(k), shortlist=None,
                       selected=None, status="expectation", chosen_return=expected["mean_chosen_return"],
                       regret=None if total is None else total/span, rerank=None if rerank is None else rerank/span,
                       recall=None if total is None else (total-rerank)/span,
                       recall_all_subsets=expected["mean_recall_loss"]/span, valid_subsets=expected["valid"],
                       subsets=expected["subsets"], seconds=None, nonfinite=None, oob=None)
