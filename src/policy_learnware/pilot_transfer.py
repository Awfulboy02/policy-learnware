"""Estimate how much selecting a frozen pilot policy can improve on uniform selection."""
import argparse
from pathlib import Path

import numpy as np

from .data import read_json, write_json
from .policies import load_policy

TASKS = ("FingerTurnHard", "CartpoleSwingup")
WEIGHTS_S0 = (0.125, 0.375, 0.625, 0.875)
N_SELECT, N_REPORT = 16, 32


def summarize(names, returns, n_select=N_SELECT):
    """returns has axes [source, policy, paired reset]; separate selection and reporting."""
    if not names:
        return dict(status="no_qualified_policies", requests=[], equal_request_mean=None)
    select = returns[:, :, :n_select].mean(axis=2)
    report = returns[:, :, n_select:]
    mean = report.mean(axis=2)
    # The uniform policy lottery is integrated exactly on every initial state.
    uniform = report.mean(axis=1)
    # Use the same within-source bootstrap resamples for all four requests.
    rng = np.random.default_rng(607)
    n = report.shape[2]
    indices = rng.integers(n, size=(2, 2000, n))
    same_panel_gap = []
    heldout_gap = []
    boot_means = []
    requests = []
    for weight in WEIGHTS_S0:
        mix = np.array([weight, 1 - weight])
        winner = int(np.argmax(mix @ select))
        selected_mean = float(mix @ mean[:, winner])
        uniform_mean = float(mix @ uniform.mean(axis=1))
        diffs = report[:, winner] - uniform
        boot = sum(mix[s] * diffs[s][indices[s]].mean(axis=1) for s in range(2))
        gap = selected_mean - uniform_mean
        apparent = float(np.max(mix @ mean) - uniform_mean)
        requests.append(dict(weight_s0=weight, selected_on_independent_panel=names[winner],
                             selected_return=selected_mean, uniform_return=uniform_mean,
                             selected_minus_uniform=gap,
                             paired_ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                             report_panel_max_minus_uniform=apparent))
        heldout_gap.append(gap)
        same_panel_gap.append(apparent)
        boot_means.append(boot)
    return dict(status="ok" if len(names) > 1 else "singleton_pool",
                requests=requests, equal_request_mean=dict(
                    selected_minus_uniform=float(np.mean(heldout_gap)),
                    paired_ci95=np.quantile(np.mean(boot_means, axis=0), [0.025, 0.975]).tolist(),
                    report_panel_max_minus_uniform=float(np.mean(same_panel_gap))))


def run(task, directories, out):
    from .expansion import evaluate, panel_seeds
    from .expansion_env import create_env

    candidates = {}
    source_counts = {"s0": 0, "s1": 0}
    for directory in directories:
        row = read_json(directory / "result.json")
        if row["task"] != task:
            raise ValueError(f"{directory} belongs to {row['task']}, expected {task}")
        if row["qualification"]["passed"]:
            key = f"{row['source']}-{row['algorithm']}-r{row['seed']}"
            if key in candidates:
                raise ValueError(f"duplicate pilot candidate: {key}")
            candidates[key] = row["policy"]
            source_counts[row["source"]] += 1

    names = sorted(candidates)
    sources = ("s0", "s1")
    seeds = {s: panel_seeds(21 + 2 * i, N_SELECT) + panel_seeds(22 + 2 * i, N_REPORT)
             for i, s in enumerate(sources)}
    episodes = {}
    envs = {}
    for name in names:
        checkpoint = candidates[name]
        path = out.parent / out.stem / f"{name}.json"
        if path.is_file():
            cell = read_json(path)
            if cell["policy"] != checkpoint or cell["seeds"] != seeds:
                raise ValueError(f"different target panel already present at {path}")
        else:
            policy = load_policy(checkpoint)
            by_source = {}
            for source in sources:
                if source not in envs:
                    envs[source] = create_env(task, source, len(seeds[source]), seed=0)
                evidence, _ = evaluate(policy, envs[source], seeds[source])
                if not np.isfinite(evidence["returns"]).all():
                    raise ValueError(f"{name}: nonfinite return on {source}")
                by_source[source] = {"returns": evidence["returns"], "lengths": evidence["lengths"]}
            cell = dict(task=task, candidate=name, policy=checkpoint, seeds=seeds, by_source=by_source)
            write_json(path, cell)
            print(f"{task} {name}: completed {2 * (N_SELECT + N_REPORT)} held-out episodes", flush=True)
        episodes[name] = cell["by_source"]
    returns = np.array([[episodes[name][source]["returns"] for name in names] for source in sources])
    result = summarize(names, returns)
    if len(names) > 1 and not all(source_counts.values()):
        result["status"] = "single_source_pool"
    write_json(out, dict(task=task, qualified=len(names), qualified_by_source=source_counts,
                         two_source_comparison=all(source_counts.values()), evaluated_candidates=names,
                         attempted_results=len(directories), selection_episodes_per_source=N_SELECT,
                         report_episodes_per_source=N_REPORT, horizon=1000, gamma=1, **result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="candidate training directories")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.task, args.runs, args.out)


if __name__ == "__main__":
    main()
