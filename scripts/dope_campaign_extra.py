"""Full-pool Google SAC estimators on one fixed four-episode D4RL request."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from dope_benchmark import score
from policy_learnware.continuous_dice import estimate_dice
from policy_learnware.continuous_ratio import estimate_ratios
from policy_learnware.data import load_episode, read_json, write_json
from policy_learnware.policies import load_policy
from policy_learnware.ratio import METHODS as RATIO


DICE = ("dualdice", "bestdice")
GROUPS = {"ratios": ("is", "wis", "pdis", "wpdis"), "dr+wdr": ("dr", "wdr")}


def log_diagnostics(episodes):
    actions = np.concatenate([ep.actions for ep in episodes])
    info = dict(rows=len(actions), action_abs_max=float(np.abs(actions).max()),
                action_saturated_rows=int((np.abs(actions) >= 1).any(axis=1).sum()))
    if all(ep.behavior_log_prob is not None for ep in episodes):
        beta = np.concatenate([ep.behavior_log_prob for ep in episodes])
        finite = beta[np.isfinite(beta)]
        info.update(recorded_log_density_rows=len(beta), nonfinite_log_density_rows=len(beta)-len(finite),
                    log_density_range=[float(finite.min()), float(finite.max())] if len(finite) else None,
                    extreme_log_density_rows=int((np.abs(finite) > 100).sum()))
    return info


def run(args):
    started = perf_counter()
    catalog = read_json(args.catalog)
    cfg = catalog["settings"]
    if cfg["dope_protocol"] != "google":
        raise ValueError("this panel requires the Google stochastic SAC protocol")
    entry = read_json(args.requests)["requests"][args.request]
    episodes = [load_episode(path, cfg["horizon"]) for path in entry["episodes"]]
    methods = GROUPS.get(args.method, (args.method,))
    results = {m: {} for m in methods}
    info = log_diagnostics(episodes)
    behavior = load_policy(entry["behavior_policy"], seed=args.seed) if "mrdr" in methods and "behavior_policy" in entry else None
    names = sorted(catalog["policies"])
    common = dict(horizon=cfg["horizon"], gamma=cfg["gamma"], steps=args.steps, seed=args.seed, device="cpu")
    durations = {}
    for name in names:
        t = perf_counter()
        if args.method == "mrdr" and behavior is None:
            rows = {"mrdr": dict(status="unavailable", value=None,
                                 reason="no generating behavior distribution for counterfactual actions")}
        else:
            actor = load_policy(catalog["policies"][name]["policy"], seed=args.seed)
            if args.method in DICE:
                rows = {args.method: estimate_dice(episodes, actor, method=args.method, **common)}
            else:
                rows = estimate_ratios(episodes, actor, methods=methods, folds=2, behavior=behavior, **common)
                for row in rows.values():
                    row["support_check"] = "stochastic_SAC_action_domain; finite_sample_coverage_unverified"
        for method, row in rows.items():
            results[method][name] = row
        durations[name] = perf_counter() - t
    seconds = perf_counter() - started
    runs, scores = {}, {}
    for method, rows in results.items():
        estimates = {name: row["value"] for name, row in rows.items()}
        complete = all(row["status"] == "ok" for row in rows.values())
        selected = max(names, key=estimates.get) if complete else None
        run = dict(task=cfg["task"], split=entry["split"], request=args.request, horizon=cfg["horizon"],
                   gamma=cfg["gamma"], dope_protocol="google", method=method, retrieval="all",
                   status="ok" if complete else "unavailable", estimates=estimates, selected=selected,
                   seconds=dict(request_call=seconds, by_candidate=durations), shared_methods=list(methods),
                   seed=args.seed, steps=args.steps if method in (*DICE, "dr", "wdr", "mrdr") else None,
                   reference_episode_indices=entry["reference_episode_indices"],
                   reasons=dict(Counter(r["reason"] for r in rows.values() if "reason" in r)),
                   candidates=rows)
        runs[method] = run
        scores[method] = score(run, args.judge)
    return dict(runs=runs, scores=scores, logging=info, protocol=dict(
        behavior_density_field="infos/action_log_probs",
        behavior_provenance=("D4RL collect_data.py logs the generating policy density and stitch_dataset.py "
                             "concatenates component logs; convert_buffer.py copies the exploration buffer's action_log_prob."),
        assumptions=("Importance ratios use recorded generating densities and Google SAC joint action densities "
                     "in [-1,1]; full trajectory coverage cannot be verified from four episodes. DICE additionally "
                     "requires target occupancy coverage; empirical flow residual and weight ESS are diagnostic.")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "requests", "judge", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--request", required=True)
    p.add_argument("--method", choices=(*RATIO, *DICE, *GROUPS), required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    write_json(args.out, run(args))
