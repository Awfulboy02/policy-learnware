"""Prepare one D4RL-v2 / DOPE pool or score its full-pool return estimates."""
import argparse
from pathlib import Path

import numpy as np

from policy_learnware.data import read_json, write_json
from policy_learnware.dope import PROTOCOLS, SPLITS, TASKS, candidate_specs, prepare_request


def prepare(catalog, dataset, out, budget, seed, task="halfcheetah", split="medium-replay",
            protocol="google"):
    filename = Path(dataset).stem.replace("_", "-")
    published = {f"{env}-{part}-v2" for env in TASKS for part in SPLITS}
    if filename in published and filename != f"{task}-{split}-v2":
        raise ValueError(f"dataset {filename} differs from requested {task}-{split}-v2")
    policies = candidate_specs(catalog, task, protocol)
    entry = prepare_request(dataset, out.resolve() / "episodes", budget, seed, split)
    settings = dict(task=TASKS[task], horizon=1000, gamma=.995, dope_protocol=protocol)
    write_json(out / "requests.json", {"requests": {split: entry}})
    write_json(out / "catalog.json", {"settings": settings, "policies": policies})


def _ranks(values):
    # Average ranks for tied estimates, including when multiple policies score zero.
    _, group, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[group]


def _correlation(a, b):
    if np.ptp(a) and np.ptp(b):
        return float(np.corrcoef(a, b)[0, 1])
    return None


def score(run, judge_dir):
    """Compare full-pool estimates to matched, held-out Gym returns."""
    meta = read_json(judge_dir / "protocol.json")
    returns = read_json(judge_dir / "returns.json")
    # The original HalfCheetah rank and judge predate the action-mode field.
    for field in ("task", "horizon", "gamma", "dope_protocol"):
        default = "google" if field == "dope_protocol" else None
        if run.get(field, default) != meta.get(field, default):
            raise ValueError(f"estimate and judge disagree on {field}")
    truth = {name: float(np.mean(values)) for name, values in returns.items()}
    names = list(run.get("shortlist", sorted(truth)))
    pool = run.get("pool", list(truth))
    if set(pool) != truth.keys() or not names or len(set(names)) != len(names) or not set(names) <= truth.keys():
        raise ValueError("shortlist and full-pool reference disagree with the judge")
    estimates = run["estimates"]
    raw = run.get("method") == "rkme"
    if (not raw and set(estimates) != set(names)) or run.get("estimate_kind", "return") != "return":
        raise ValueError("score requires return estimates for exactly the ranked candidates")
    true = np.array([truth[name] for name in names])
    if not np.isfinite(list(truth.values())).all():
        raise ValueError("nonfinite judge returns")
    pred = np.array([estimates[name] for name in names], dtype=float) if not raw else np.array([])
    best = max(truth.values())
    span = best - min(truth.values())
    recalled = float(true.max())
    result = dict(task=meta["task"], split=run.get("split"), horizon=meta["horizon"],
                  gamma=meta["gamma"], dope_protocol=meta.get("dope_protocol", "google"),
                  label_source=str((judge_dir / "returns.json").resolve()),
                  candidates=len(names), panel_size=meta.get("panel_size", len(truth)),
                  finite_estimates=int(np.isfinite(pred).sum()), status="unavailable",
                  full_pool_best=best, shortlist_best=recalled, recall_loss=best-recalled,
                  rerank_loss=None, selected=None, chosen_return=None, raw_mae=None, normalized_mae=None,
                  pearson=None, spearman=None, raw_regret_at_1=None, normalized_regret_at_1=None)
    if not np.isfinite(pred).all():
        return result
    selected = run.get("selected") if "selected" in run else names[int(np.argmax(pred))]
    if selected is None:
        return result
    i = names.index(selected)
    if not raw and pred[i] != pred.max():
        raise ValueError("selected policy does not maximize the estimated return")
    gap = best - true[i]
    result.update(status="ok", selected=selected, chosen_return=float(true[i]), raw_regret_at_1=float(gap),
                  rerank_loss=float(recalled - true[i]), normalized_regret_at_1=float(gap / span) if span else None)
    if not raw and len(names) == len(truth):
        mae = float(np.abs(pred - true).mean())
        result.update(raw_mae=mae, normalized_mae=mae / span if span else None,
                      pearson=_correlation(true, pred), spearman=_correlation(_ranks(true), _ranks(pred)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    a = subs.add_parser("prepare")
    a.add_argument("--catalog-jsonl", type=Path, required=True)
    a.add_argument("--dataset", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--task", choices=TASKS, required=True)
    a.add_argument("--split", choices=SPLITS, required=True)
    a.add_argument("--protocol", choices=PROTOCOLS, required=True)
    panel = a.add_mutually_exclusive_group()
    panel.add_argument("--budget", type=int, default=4, help="number of complete request episodes")
    panel.add_argument("--all-episodes", action="store_true")
    a.add_argument("--seed", type=int, default=0)
    s = subs.add_parser("score")
    s.add_argument("--ranking", type=Path, required=True,
                   help="rank output or JSON with task, horizon, gamma, dope_protocol and estimates by ID")
    s.add_argument("--judge", type=Path, required=True, help="directory with returns.json and protocol.json")
    s.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.catalog_jsonl, args.dataset, args.out, None if args.all_episodes else args.budget,
                args.seed, args.task, args.split, args.protocol)
    else:
        write_json(args.out, score(read_json(args.ranking), args.judge))


if __name__ == "__main__":
    main()
