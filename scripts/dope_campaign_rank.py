"""Run paired DOPE retrieval and local scoring with one frozen estimator."""
import argparse
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from dope_benchmark import score
from policy_learnware.data import read_json, write_json
from policy_learnware.ope import fit_fqe_critic
from policy_learnware.pipeline import rank
from policy_learnware.policies import load_policy

METHODS = ("raw", "fqe", "pam", "pcm", "adm-L1", "adm-L4", "adm-v2-L4")
RECALL_SEED = 7459


def fit_fqe(args):
    from dope_fit import load_training_episodes

    started = perf_counter()
    cfg, episodes, provenance = load_training_episodes(args.bundle, limit=args.episodes, seed=args.seed)
    catalog = read_json(args.bundle / "catalog.json")
    policy = load_policy(catalog["policies"][args.candidate]["policy"], seed=args.seed)
    critic = fit_fqe_critic(episodes, policy, cfg["horizon"], cfg["gamma"], seed=args.seed, steps=args.steps)
    checkpoint = dict(**critic.checkpoint(), settings=cfg, candidate=args.candidate, seed=args.seed,
                      steps=args.steps, fit_seconds=perf_counter() - started,
                      episodes=len(episodes), transitions=sum(len(ep.rewards) for ep in episodes),
                      split=provenance["split"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        pending = Path(tmp) / "fqe.pt"
        torch.save(checkpoint, pending)
        pending.replace(args.out)


def random_expectation(estimates, truth, k):
    """Every uniformly sampled shortlist has equal probability, including abstentions."""
    names = sorted(estimates)
    best = max(truth.values())
    chosen, recalls, reranks = [], [], []
    count = 0
    for subset in combinations(names, k):
        count += 1
        recalled = max(truth[name] for name in subset)
        recalls.append(best - recalled)
        if all(estimates[name] is not None for name in subset):
            winner = max(subset, key=estimates.__getitem__)
            chosen.append(truth[winner])
            reranks.append(recalled - truth[winner])
    mean_return = float(np.mean(chosen)) if chosen else None
    return dict(subsets=count, valid=len(chosen), returned_fraction=len(chosen) / count,
                mean_chosen_return=mean_return,
                mean_regret_valid=best - mean_return if chosen else None,
                mean_recall_loss=float(np.mean(recalls)),
                mean_rerank_loss_valid=float(np.mean(reranks)) if chosen else None)


def compare_scores(full, arm):
    differences = []
    for candidate, value in arm["estimates"].items():
        reference = full["estimates"][candidate]
        if reference is None or value is None:
            if reference != value:
                raise ValueError(f"different finite status on paired candidate {candidate}")
        elif not np.isclose(reference, value, rtol=1e-6, atol=1e-6):
            raise ValueError(f"paired candidate {candidate} changed from {reference} to {value}")
        else:
            differences.append(abs(reference-value))
    return max(differences, default=0.)


def paired_rank(args):
    cat = args.bundle / "catalog.json"
    requests = args.bundle / "requests.json"
    pool_size = len(read_json(cat)["policies"])
    if args.method != "raw" and args.model is None:
        raise ValueError("a fitted critic directory or a frozen dynamics model is required")
    is_fqe = args.method == "fqe"
    estimator = {"raw": "rkme", "fqe": "fqe"}.get(args.method, "model-return")
    modes = [("raw", "rkme", 1)] if args.method == "raw" else [
        ("all", "all", pool_size),
        *((f"{r}-{k}", r, k) for k in (2, 4) for r in ("random", "rkme"))]
    verify_all = args.method != "raw" and args.request == "q00" and args.seed == 0
    if verify_all:
        modes.append(("rkme-all-check", "rkme", pool_size))
    runs = {}
    # Rotate cold-start order across requests and seeds; each arm reloads its candidate artifacts.
    order = np.random.default_rng([args.seed, *args.request.encode()]).permutation(len(modes))
    for index in order:
        label, retrieval, k = modes[index]
        report = rank(cat, requests, args.request, k=k, method=estimator, retrieval=retrieval,
                      seed=args.seed, device="cpu", nested_random=True, retrieval_seed=RECALL_SEED,
                      fqe_dir=args.model if is_fqe else None, dynamics=None if is_fqe else args.model)
        if estimator == "model-return":
            name = report["backbone"]
            if name.startswith("adm"):
                name += f"-L{report['span']}"
            if name != args.method:
                raise ValueError(f"expected {args.method}, model supplied was {name}")
        runs[label] = report
    # No independent rollout label is opened until every candidate selection is sealed.
    result = dict(task=report["task"], split=report["split"], request=args.request, seed=args.seed,
                  method=args.method, model=str(args.model) if args.model else None,
                  arms={}, random_expectation={}, consistency={})
    if args.method != "raw":
        full = runs["all"]
        result["consistency"]["max_candidate_delta"] = max(compare_scores(full, arm) for arm in runs.values())
        if verify_all:
            verification = runs.pop("rkme-all-check")
            if set(verification["shortlist"]) != set(full["pool"]) or verification["selected"] != full["selected"]:
                raise ValueError("RKME k=N did not reproduce the full-pool selection")
            result["consistency"]["rkme_k_equals_n"] = True
        truth = {name: float(np.mean(v)) for name, v in read_json(args.judge / "returns.json").items()}
        result["random_expectation"] = {str(k): random_expectation(full["estimates"], truth, k) for k in (2, 4)}
    for name, run in runs.items():
        result["arms"][name] = dict(run=run, score=score(run, args.judge))
    write_json(args.out, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fqe = sub.add_parser("fit-fqe")
    fqe.add_argument("--candidate", required=True)
    fqe.add_argument("--steps", type=int, default=4000)
    fqe.add_argument("--episodes", type=int, help="optional public training segment budget")
    panel = sub.add_parser("rank")
    panel.add_argument("--request", required=True)
    panel.add_argument("--method", choices=METHODS, required=True)
    panel.add_argument("--model", type=Path)
    panel.add_argument("--judge", type=Path, required=True)
    for command in (fqe, panel):
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "fit-fqe":
        fit_fqe(args)
    else:
        paired_rank(args)


if __name__ == "__main__":
    main()
